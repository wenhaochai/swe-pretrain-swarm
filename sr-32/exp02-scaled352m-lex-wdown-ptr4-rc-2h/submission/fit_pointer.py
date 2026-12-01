"""Unified 8-GPU Window-Balanced Out-of-Sample Post-Training Stack (`fit_pointer.py`).

Calibrates and fits 4 strictly causal post-training components sequentially on unseen-repo train-split holdout trajectories
(`fit_docs` / `val_docs`, strictly train-split only, zero data-derived hard-coded constants):
  1. Stage A: Hyperball/Geodesic Tail SWA vs `last` static gate on unseen `val_docs`, then `fold_surface_rows()`.
  2. Stage B: Zero-Stale-KV Final-SwiGLU `W_down` + `chunk=256` 3TS Spherical+Conjugate `lm_head` DynEval on `val_docs`.
  3. Stage C: `<tool_call>`-Scoped 4-View LM-Guided `SessionPointer` fit on `fit_docs` TTA `(h, logits)` & gated on `val_docs`.
  4. Stage D: Document-Isolated Completed-Span `RenderedCopy` (`Bonus`) fit on `fit_docs` `Pointer(TTA)` logits & gated on `val_docs`.
"""
from concurrent.futures import ThreadPoolExecutor
import copy
import math
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from nanotb.score import assistant_spans, model_output_mask, span_bytes, tool_args_spans, tool_call_spans
import model as M
import rendercopy as RC
from pointer import SessionPointer, call_positions


def compute_head_fisher(row_nu: torch.Tensor, cum_b2_head: float = 0.0, alpha: float = 4.0, device=None) -> torch.Tensor:
    """Empirical-Bayes median-normalized inverse-RMS Fisher prior matching `nanotb-30` / `sr-18` 3TS DynEval."""
    bc2 = max(1e-6, 1.0 - float(cum_b2_head))
    row_v = row_nu.detach().float() / bc2
    if device is not None:
        row_v = row_v.to(device=device)
    pos = row_v[row_v > 0]
    if pos.numel() >= 16 and float(alpha) > 0.0:
        med_v = max(float(pos.median().item()), 1e-30)
        rel = (row_v / med_v).clamp(min=0.0, max=256.0)
        phi_prior = torch.rsqrt(1.0 + float(alpha) * rel)
    else:
        phi_prior = torch.ones_like(row_v)
    return phi_prior.contiguous()


def prepare_holdout_docs(holdout_texts_or_docs: list, ctok, seq_len: int, smoke_mode: bool = False) -> list:
    """Converts raw `holdout_texts` (`list[str]`) or pre-built `dict`s into `{"ids", "arg_mask", "arg_bytes"}`."""
    if not holdout_texts_or_docs:
        return []
    if isinstance(holdout_texts_or_docs[0], dict):
        return list(holdout_texts_or_docs)

    is_custom = isinstance(ctok, M.CopyTikTok)

    def _proc_one(text: str):
        if not text:
            return None
        if smoke_mode and len(text) > seq_len * 24:
            text = text[:seq_len * 24]
        if is_custom:
            ids_list = ctok.encode(text)
            offs_list = ctok.token_offsets(text)
        else:
            enc = ctok.encode(text, add_special_tokens=False)
            ids_list = enc.ids
            offs_list = enc.offsets
        if len(ids_list) < 16 or not offs_list:
            return None
        asst_sp = assistant_spans(text)
        tc_sp = tool_call_spans(text, asst_sp)
        a_spans = tool_args_spans(text, tc_sp)
        a_bytes = span_bytes(text, a_spans)
        if a_bytes <= 0:
            return None
        offs_np = np.asarray(offs_list, dtype=np.int64)
        a_mask = model_output_mask(text, offs_np, a_spans)
        if not bool(a_mask.any()):
            return None
        return {
            "ids": np.asarray(ids_list, dtype=np.int64),
            "arg_mask": np.asarray(a_mask, dtype=bool),
            "arg_bytes": float(a_bytes),
        }

    n_workers = min(8, max(1, len(holdout_texts_or_docs)))
    if n_workers <= 1:
        out = [_proc_one(t) for t in holdout_texts_or_docs]
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            out = list(ex.map(_proc_one, holdout_texts_or_docs))
    return [d for d in out if d is not None]


def _split_fit_val_docs(holdout_docs: list):
    n = len(holdout_docs)
    if n <= 1:
        return list(holdout_docs), list(holdout_docs), True
    val_docs = [d for i, d in enumerate(holdout_docs) if (i % 5) == 0]
    fit_docs = [d for i, d in enumerate(holdout_docs) if (i % 5) != 0]
    if not val_docs:
        val_docs = [holdout_docs[0]]
        fit_docs = list(holdout_docs[1:])
    if not fit_docs:
        fit_docs = list(val_docs)
        return fit_docs, val_docs, True
    return fit_docs, val_docs, False


def _build_sliding_window_meta(docs: list, seq_len: int):
    """Builds `nanotb.bpb`-identical half-stride sliding windows across `docs`.
    Each entry: `(doc_idx, sf, win_ids_list, q_idx_np, tgt_q_np, arg_bytes_doc_contrib)`.
    """
    S = max(1, seq_len // 2)
    doc_bytes = np.zeros(len(docs), dtype=np.float64)
    windows = []
    for d_idx, doc in enumerate(docs):
        ids_np = doc["ids"]
        a_mask = doc["arg_mask"]
        n_tok = int(len(ids_np))
        if n_tok < 2 or not bool(a_mask.any()):
            continue
        doc_bytes[d_idx] = max(1.0, float(doc.get("arg_bytes", 0)))
        lo = 0
        prev = 0
        while lo < n_tok:
            hi = min(lo + seq_len, n_tok)
            sf = max(1, prev - lo)
            win_len = hi - lo
            win_mask = a_mask[lo:hi]
            if win_len > sf and bool(win_mask[sf:win_len].any()):
                sel_rel = np.flatnonzero(win_mask[sf:win_len])
                q_idx_np = (sel_rel + (sf - 1)).astype(np.int64)
                win_slice = ids_np[lo:hi]
                tgt_q_np = win_slice[q_idx_np + 1].astype(np.int64)
                windows.append((d_idx, sf, win_slice.tolist(), q_idx_np, tgt_q_np))
            if hi == n_tok:
                break
            prev = hi
            lo += S
    # Sort longest-first before `windows[rank::world]` round-robin to prevent NCCL collective load imbalance
    windows.sort(key=lambda w: (-len(w[2]), -len(w[3]), w[0]))
    return windows, doc_bytes


@torch.no_grad()
def _eval_static_val_bpb(model, my_val_wins, n_val_docs: int, val_doc_bytes_np: np.ndarray, rope_cos, rope_sin, eos_id: int, eot_id: int, device, use_ddp: bool):
    ln2 = math.log(2.0)
    doc_bits = torch.zeros(max(1, n_val_docs), dtype=torch.float64, device=device)
    Wh_dt = None
    for (d_idx, _sf, win_ids_list, q_idx_np, tgt_q_np) in my_val_wins:
        T_w = len(win_ids_list)
        ids_2d = torch.tensor([win_ids_list], dtype=torch.long, device=device)
        cu_r, _, pos_r, dk_r = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
        cos_r = rope_cos.index_select(0, pos_r)
        sin_r = rope_sin.index_select(0, pos_r)
        ids_1d = ids_2d.reshape(-1)
        lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
        sl_r = (~dk_r) | (ids_1d == eot_id) if eot_id >= 0 else (~dk_r)
        h_s = model.hidden(ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, T_w), log_pos=lp_r, sink_local=sl_r)
        if Wh_dt is None or Wh_dt.dtype != h_s.dtype:
            Wh_dt = model.lm_head.weight.detach().to(h_s.dtype)
        q_idx = torch.from_numpy(q_idx_np).to(device=device, dtype=torch.long)
        tgt_q = torch.from_numpy(tgt_q_np).to(device=device, dtype=torch.long)
        logits_q = (h_s.index_select(0, q_idx) @ Wh_dt.t()).float()
        bits = float((F.cross_entropy(logits_q, tgt_q, reduction="sum") / ln2).double().item())
        doc_bits[d_idx] += bits
    if use_ddp:
        dist.all_reduce(doc_bits, op=dist.ReduceOp.SUM)
    db_cpu = doc_bits.cpu().numpy()
    valid = val_doc_bytes_np > 0
    if not bool(valid.any()):
        return 0.0, np.zeros(0, dtype=np.float64)
    tot_bpb = float(db_cpu[valid].sum() / val_doc_bytes_np[valid].sum())
    per_doc = db_cpu[valid] / val_doc_bytes_np[valid]
    return tot_bpb, per_doc


@torch.no_grad()
def _cache_trunk_features(model, my_wins, rope_cos, rope_sin, role_tbl, eos_id: int, eot_id: int, device, need_mlp_split: bool):
    """Caches compact per-window trunk representations on `my_wins`."""
    blk_last = model.layers[-1] if len(model.layers) > 0 else None
    can_split = need_mlp_split and (blk_last is not None) and (blk_last.mlp_dim > 0)
    cached = []
    for (d_idx, sf, win_ids_list, q_idx_np, tgt_q_np) in my_wins:
        T_w = len(win_ids_list)
        ids_2d = torch.tensor([win_ids_list], dtype=torch.long, device=device)
        cu_r, _, pos_r, dk_r = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
        cos_r = rope_cos.index_select(0, pos_r)
        sin_r = rope_sin.index_select(0, pos_r)
        ids_1d = ids_2d.reshape(-1)
        lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
        sl_r = (~dk_r) | (ids_1d == eot_id) if eot_id >= 0 else (~dk_r)
        if can_split:
            x_mid, act = model.hidden(
                ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, T_w),
                log_pos=lp_r, sink_local=sl_r, return_final_mlp_split=True,
            )
            dt = x_mid.dtype
            o_all = F.linear(act, blk_last.w_down.weight.to(dt)).float()
            r1 = torch.rsqrt(o_all.square().mean(dim=-1, keepdim=True) + blk_last.eps)
            x_out = x_mid.float() + o_all * r1 * blk_last.post_mlp_layernorm.float()
            r2 = torch.rsqrt(x_out.square().mean(dim=-1, keepdim=True) + blk_last.eps)
            h_static = (x_out * r2 * model.norm.float()).to(dt)
        else:
            x_mid, act = None, None
            h_static = model.hidden(
                ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, T_w),
                log_pos=lp_r, sink_local=sl_r, return_final_mlp_split=False,
            )
        w_np, reset_np = M.compute_causal_role_and_reset(win_ids_list, role_tbl, w_think_ident=0.12)
        w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
        q_idx = torch.from_numpy(q_idx_np).to(device=device, dtype=torch.long)
        tgt_q = torch.from_numpy(tgt_q_np).to(device=device, dtype=torch.long)
        cached.append({
            "d_idx": d_idx,
            "sf": sf,
            "win_ids_list": win_ids_list,
            "ids_1d": ids_1d,
            "pos_r": pos_r,
            "q_idx": q_idx,
            "q_idx_np": q_idx_np,
            "tgt_q": tgt_q,
            "x_mid": x_mid,
            "act": act,
            "h_static": h_static,
            "w_tgt": w_tgt,
            "w_np": w_np,
            "reset_np": reset_np,
        })
    return cached


def _build_dyneval_candidates(chunk: int, has_mlp_split: bool):
    base = {
        "enabled": True,
        "head_mode": "sph_multits",
        "chunk": chunk,
        "dec_ultra": 0.42,
        "dec_fast": 0.12,
        "dec_slow": 0.010,
        "max_rel_tan": 0.30,
        "step_clip_rel": 0.35,
        "w_think_ident": 0.12,
        "gamma_neg": 1.0,
        "r0_pow": 1.0,
    }
    cands = [
        {"name": "static", "enabled": False, "chunk": chunk, "lr_head": 0.0},
        {**base, "name": "3ts_256_conserv_conj", "eta_ultra": 0.20, "eta_fast": 0.28, "eta_slow": 0.11, "eta_down": 0.0, "gamma_conj": 0.14},
        {**base, "name": "3ts_256_bal_conj", "eta_ultra": 0.26, "eta_fast": 0.36, "eta_slow": 0.15, "eta_down": 0.0, "gamma_conj": 0.14},
        {**base, "name": "3ts_256_strong_conj", "eta_ultra": 0.32, "eta_fast": 0.42, "eta_slow": 0.18, "eta_down": 0.0, "gamma_conj": 0.16},
    ]
    if has_mlp_split:
        cands.extend([
            {
                **base, "name": "wdown06_3ts_256_bal",
                "eta_ultra": 0.25, "eta_fast": 0.35, "eta_slow": 0.14,
                "eta_down": 0.0006, "dec_down": 0.04, "max_rel_down": 0.03, "gamma_conj": 0.14,
            },
            {
                **base, "name": "wdown12_3ts_256_bal",
                "eta_ultra": 0.25, "eta_fast": 0.35, "eta_slow": 0.14,
                "eta_down": 0.0012, "dec_down": 0.04, "max_rel_down": 0.03, "gamma_conj": 0.14,
            },
            {
                **base, "name": "wdown08_3ts_256_strong",
                "eta_ultra": 0.30, "eta_fast": 0.40, "eta_slow": 0.17,
                "eta_down": 0.0008, "dec_down": 0.04, "max_rel_down": 0.03, "gamma_conj": 0.15,
            },
        ])
    return cands


@torch.no_grad()
def _materialize_post_dyneval_windows(
    model, my_wins, rope_cos, rope_sin, role_tbl, bij_lut, head_fisher,
    dyn_cfg: dict, eos_id: int, eot_id: int, tc_enter: int, tc_leave: int, device, pre_cached=None,
):
    """Computes post-DynEval `(h_ptr, logits_q_bf16, in_tc)` on `my_wins` and frees intermediate `x_mid/act`."""
    Wh0 = model.lm_head.weight.detach().float()
    blk_last = model.layers[-1] if len(model.layers) > 0 else None
    eta_down = float(dyn_cfg.get("eta_down", 0.0))
    use_down = bool(dyn_cfg.get("enabled", False)) and (eta_down > 0.0) and (blk_last is not None) and (blk_last.mlp_dim > 0)
    use_dyn = bool(dyn_cfg.get("enabled", False)) and (
        float(dyn_cfg.get("eta_ultra", 0.0))
        + float(dyn_cfg.get("eta_fast", 0.0))
        + float(dyn_cfg.get("eta_slow", 0.0))
        + eta_down
        + float(dyn_cfg.get("lr_head", 0.0))
        > 0.0
    )

    out_records = []
    iterable = pre_cached if pre_cached is not None else my_wins
    for item in iterable:
        if pre_cached is not None:
            d_idx = item["d_idx"]
            win_ids_list = item["win_ids_list"]
            ids_1d = item["ids_1d"]
            pos_r = item["pos_r"]
            q_idx = item["q_idx"]
            q_idx_np = item["q_idx_np"]
            tgt_q = item["tgt_q"]
            w_tgt = item["w_tgt"]
            w_np = item["w_np"]
            reset_np = item["reset_np"]
            if use_down and item["x_mid"] is not None:
                f_split = (item["x_mid"], item["act"], blk_last.w_down.weight, blk_last.post_mlp_layernorm, model.norm, blk_last.eps)
                h_static = None
            else:
                f_split = None
                h_static = item["h_static"]
        else:
            d_idx, _sf, win_ids_list, q_idx_np, tgt_q_np = item
            T_w = len(win_ids_list)
            ids_2d = torch.tensor([win_ids_list], dtype=torch.long, device=device)
            cu_r, _, pos_r, dk_r = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
            cos_r = rope_cos.index_select(0, pos_r)
            sin_r = rope_sin.index_select(0, pos_r)
            ids_1d = ids_2d.reshape(-1)
            lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
            sl_r = (~dk_r) | (ids_1d == eot_id) if eot_id >= 0 else (~dk_r)
            if use_down:
                x_mid, act = model.hidden(
                    ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, T_w),
                    log_pos=lp_r, sink_local=sl_r, return_final_mlp_split=True,
                )
                f_split = (x_mid, act, blk_last.w_down.weight, blk_last.post_mlp_layernorm, model.norm, blk_last.eps)
                h_static = None
            else:
                h_static = model.hidden(
                    ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, T_w),
                    log_pos=lp_r, sink_local=sl_r, return_final_mlp_split=False,
                )
                f_split = None
            w_np, reset_np = M.compute_causal_role_and_reset(win_ids_list, role_tbl, w_think_ident=0.12)
            w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
            q_idx = torch.from_numpy(q_idx_np).to(device=device, dtype=torch.long)
            tgt_q = torch.from_numpy(tgt_q_np).to(device=device, dtype=torch.long)

        if use_dyn:
            logits_full, h_ptr = M.dyn_logits_from_h_static(
                Wh0, h_static, ids_1d, w_tgt, w_np, reset_np, head_fisher, dyn_cfg,
                bij_lut=bij_lut, final_mlp_split=f_split, return_h=True,
            )
            logits_q = logits_full.index_select(0, q_idx).to(torch.bfloat16)
            del logits_full
        else:
            h_ptr = h_static
            logits_q = (h_ptr.index_select(0, q_idx) @ Wh0.to(h_ptr.dtype).t()).to(torch.bfloat16)

        if tc_enter >= 0 and tc_leave >= 0:
            cp = call_positions(ids_1d, tc_enter, tc_leave, eot_id, doc_pos=pos_r)
            in_tc = torch.isin(q_idx, cp) if int(cp.numel()) > 0 else torch.zeros_like(q_idx, dtype=torch.bool)
        else:
            in_tc = torch.ones_like(q_idx, dtype=torch.bool)

        out_records.append({
            "d_idx": d_idx,
            "win_ids_list": win_ids_list,
            "ids_1d": ids_1d,
            "pos_r": pos_r,
            "q_idx": q_idx,
            "q_idx_np": q_idx_np,
            "tgt_q": tgt_q,
            "in_tc": in_tc,
            "h_ptr": h_ptr.detach(),
            "logits_q": logits_q.detach(),
        })
    return out_records


@torch.no_grad()
def _eval_pointer_val_bpb(ptr, val_recs, n_val_docs: int, val_doc_bytes_np: np.ndarray, device, use_ddp: bool):
    ln2 = math.log(2.0)
    doc_bits = torch.zeros(max(1, n_val_docs), dtype=torch.float64, device=device)
    ptr.eval()
    for rec in val_recs:
        in_tc = rec["in_tc"]
        q_idx = rec["q_idx"]
        tgt_q = rec["tgt_q"]
        l_q = rec["logits_q"]
        if bool(in_tc.any()):
            state = ptr.prepare(rec["ids_1d"], rec["h_ptr"], doc_pos=rec["pos_r"])
            if bool(in_tc.all()):
                nll_p, _ = ptr.step_batch(rec["ids_1d"], rec["h_ptr"], q_idx, l_q, state, target=tgt_q)
                bits = float((nll_p.double().sum() / ln2).item())
            else:
                q_tc = q_idx[in_tc]
                t_tc = tgt_q[in_tc]
                l_tc = l_q[in_tc]
                nll_p, _ = ptr.step_batch(rec["ids_1d"], rec["h_ptr"], q_tc, l_tc, state, target=t_tc)
                nll_non = F.cross_entropy(l_q[~in_tc].float(), tgt_q[~in_tc], reduction="sum")
                bits = float(((nll_p.double().sum() + nll_non.double()) / ln2).item())
        else:
            bits = float((F.cross_entropy(l_q.float(), tgt_q, reduction="sum") / ln2).double().item())
        doc_bits[rec["d_idx"]] += bits
    if use_ddp:
        dist.all_reduce(doc_bits, op=dist.ReduceOp.SUM)
    db_cpu = doc_bits.cpu().numpy()
    valid = val_doc_bytes_np > 0
    if not bool(valid.any()):
        return 0.0, np.zeros(0, dtype=np.float64)
    return float(db_cpu[valid].sum() / val_doc_bytes_np[valid].sum()), (db_cpu[valid] / val_doc_bytes_np[valid])


def _prepare_rendercopy_features(recs, ctok, eos_id: int, V: int, device):
    """Extracts exact `(d_idx, f_enr, good, lp_tgt, hit_mask)` on `tool_args` positions intersected with `RC.candidates`."""
    out_items = []
    for rec in recs:
        pos_rc, cc_rc, ff_rc = RC.candidates(rec["win_ids_list"], ctok, eos_id=eos_id)
        if len(pos_rc) == 0:
            continue
        q_np = rec["q_idx_np"]
        # Both `q_np` and `pos_rc` are strictly sorted 1D int64 arrays!
        idx_in_q = np.searchsorted(q_np, pos_rc)
        in_bounds = (idx_in_q < len(q_np))
        matched = np.zeros(len(pos_rc), dtype=bool)
        matched[in_bounds] = (q_np[idx_in_q[in_bounds]] == pos_rc[in_bounds])
        if not bool(matched.any()):
            continue
        q_rows_np = idx_in_q[matched]
        cc_m = cc_rc[matched]
        ff_m = ff_rc[matched]

        q_rows = torch.from_numpy(q_rows_np).to(device=device, dtype=torch.long)
        c_t = torch.from_numpy(cc_m).to(device=device, dtype=torch.long).clamp(0, V - 1)
        f_t = torch.from_numpy(ff_m).to(device=device, dtype=torch.float32)
        logits_sub = rec["stage_c_logits_q"].index_select(0, q_rows).float()
        tgt_sub = rec["tgt_q"].index_select(0, q_rows)

        f_enr, lse, _lp = RC.enrich(logits_sub, c_t, f_t)
        lp_tgt = logits_sub.gather(1, tgt_sub[:, None]).squeeze(1) - lse.squeeze(1)
        good = f_t[:, :, 0] != 0
        hit_mask = good & (c_t == tgt_sub[:, None])
        out_items.append({
            "d_idx": rec["d_idx"],
            "f_enr": f_enr.detach(),
            "good": good.detach(),
            "lp_tgt": lp_tgt.detach(),
            "hit_mask": hit_mask.detach(),
        })
    return out_items


def _rc_exact_delta_nats(net: RC.Bonus, item: dict) -> torch.Tensor:
    """Exact $O(K)$ softmax NLL delta (in nats) identical to `CE(apply_bonus(logits), tgt) - CE(logits, tgt)`."""
    b = net(item["f_enr"])
    good = item["good"]
    b_masked = torch.where(good, b, torch.full_like(b, -1e9))
    m_b = b_masked.max(dim=-1).values.clamp_min(0.0)
    sum_exp = torch.exp(-m_b) + torch.where(good, torch.exp(b - m_b[:, None]), torch.zeros_like(b)).sum(dim=-1)
    log_part = m_b + torch.log(sum_exp)

    hit_mask = item["hit_mask"]
    has_hit = hit_mask.any(dim=-1)
    b_hit = (b * hit_mask.to(b.dtype)).sum(dim=-1)
    lp_tgt = item["lp_tgt"]
    gain_hit = torch.where(has_hit, torch.logaddexp(lp_tgt, b_hit) - lp_tgt, torch.zeros_like(lp_tgt))
    return (log_part - gain_hit).sum()


@torch.no_grad()
def verify_full_stack_causality(model, ctok, device, seq_len: int, dyn_cfg: dict, head_fisher, ptr, rc_bonus) -> float:
    """Verifies `causal_max_diff <= 1e-4` across the entire `_M` stack (`DynEval + Pointer + RenderedCopy`)."""
    was_training = model.training
    model.eval()
    chunk = max(64, int(dyn_cfg.get("chunk", 256)))
    T_test = min(seq_len, max(chunk * 3 + 32, 320))
    if T_test <= 8:
        if was_training:
            model.train()
        return 0.0

    starts = getattr(ctok, "special_tokens", None) or {}
    eos_id = int(model.c.get("eos_id", getattr(ctok, "eos_id", 0)))
    resp_id = int(starts.get("<tool_response>", -1))
    endresp_id = int(starts.get("</tool_response>", -1))
    call_id = int(starts.get("<tool_call>", -1))
    endcall_id = int(starts.get("</tool_call>", -1))

    g = torch.Generator(device="cpu").manual_seed(20261201)
    V = int(model.c["vocab"])
    seq = torch.randint(4, max(5, min(V - 16, 512)), (T_test,), generator=g, dtype=torch.long).tolist()
    # Inject realistic multi-span structure (`<tool_response> ... </tool_response>`, `<|endoftext|>`, `<tool_call> ...`)
    if T_test >= 64 and resp_id >= 0 and endresp_id >= 0 and call_id >= 0 and endcall_id >= 0:
        seq[4] = resp_id
        seq[18] = endresp_id
        seq[20] = call_id
        seq[36] = endcall_id
        seq[T_test // 2 - 6] = eos_id
        seq[T_test // 2 - 4] = resp_id
        seq[T_test // 2 + 4] = endresp_id
        seq[T_test // 2 + 6] = call_id
    else:
        seq[T_test // 2] = eos_id

    ids_a = torch.tensor([seq], dtype=torch.long, device=device)
    ids_b = ids_a.clone()
    t_cut = (2 * T_test) // 3
    ids_b[:, t_cut + 1:] = (ids_b[:, t_cut + 1:] + 19) % max(8, V - 16)

    wrap = M._M(
        model, ctok, device, seq_len,
        dyn_cfg=dyn_cfg, head_fisher=head_fisher, pointer=ptr, rc_bonus=rc_bonus,
    )
    la = wrap.logits(ids_a)[:, :t_cut + 1]
    lb = wrap.logits(ids_b)[:, :t_cut + 1]
    max_diff = float((la - lb).abs().max().item())
    if was_training:
        model.train()
    return max_diff


def fit_post_training_stack(
    model: M.MHGAU,
    opt,
    row_nu_last: torch.Tensor,
    adam_snap_last,
    ctok,
    holdout_docs: list,
    device: torch.device,
    seq_len: int,
    rank: int,
    world: int,
    use_ddp: bool,
    smoke_mode: bool = False,
    fisher_prior_alpha: float = 4.0,
    enable_swa: bool = True,
    enable_dyn_eval: bool = True,
    enable_pointer: bool = True,
    pointer_d_proj: int = 64,
    pointer_steps: int = 320,
    pointer_lr: float = 2e-3,
    enable_rendercopy: bool = True,
    rendercopy_steps: int = 320,
    rendercopy_lr: float = 4e-3,
):
    """Runs the 4-stage out-of-sample post-training calibration & fitting stack across all 8 GPUs."""
    t0 = time.perf_counter()
    was_training = model.training
    model.eval()

    V = int(model.c["vocab"])
    D = int(model.c["hidden"])
    eos_id = int(model.c.get("eos_id", M.EOS_ID))
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = M.rope_tables(seq_len, r_dim, model.c["rope_theta"], device)
    role_tbl = M.build_vocab_role_tables(ctok, V, model.c.get("bos_id", M.BOS_ID), eos_id)
    cfg_eot = int(model.c.get("eot_id", -1))
    eot_id = cfg_eot if cfg_eot >= 0 else int(role_tbl.get("eot_id", -1))
    tc_en = ctok.token_to_id("<tool_call>")
    tc_lv = ctok.token_to_id("</tool_call>")
    tc_enter = int(tc_en) if tc_en is not None else -1
    tc_leave = int(tc_lv) if tc_lv is not None else -1
    _, bij_np, _, _ = M.build_transducer_conjugate_tables(ctok, V)
    bij_lut = torch.from_numpy(bij_np).to(device=device, dtype=torch.long) if bool((bij_np >= 0).any()) else None
    cum_b2_head = float(getattr(opt, "cum_b2_head", 0.0)) if opt is not None else 0.0
    head_fisher = compute_head_fisher(row_nu_last, cum_b2_head=cum_b2_head, alpha=fisher_prior_alpha, device=device)

    chunk_default = 256 if not smoke_mode else max(64, min(256, seq_len // 2))
    static_dyn_cfg = {"name": "static", "enabled": False, "chunk": chunk_default, "lr_head": 0.0}

    holdout_docs = prepare_holdout_docs(holdout_docs, ctok, seq_len=seq_len, smoke_mode=smoke_mode)
    if not holdout_docs:
        model.fold_surface_rows()
        if was_training:
            model.train()
        return head_fisher, static_dyn_cfg, None, None, {"status": "no_holdout_docs"}

    fit_docs, val_docs, shared_fallback = _split_fit_val_docs(holdout_docs)
    val_wins, val_doc_bytes_np = _build_sliding_window_meta(val_docs, seq_len)
    fit_wins, fit_doc_bytes_np = _build_sliding_window_meta(fit_docs, seq_len)
    my_val_wins = val_wins[rank::world] if use_ddp else val_wins
    my_fit_wins = fit_wins[rank::world] if use_ddp else fit_wins

    valid_val_mask = val_doc_bytes_np > 0
    n_valid_val_docs = int(valid_val_mask.sum())
    tot_val_bytes = float(val_doc_bytes_np[valid_val_mask].sum())
    ln2 = math.log(2.0)

    if n_valid_val_docs == 0 or tot_val_bytes <= 0.0:
        model.fold_surface_rows()
        if was_training:
            model.train()
        return head_fisher, static_dyn_cfg, None, None, {"status": "zero_val_arg_bytes"}

    # =========================================================================
    # Stage A: Hyperball/Geodesic Tail SWA vs `last` Gate on Unseen `val_docs`
    # =========================================================================
    t_s0 = time.perf_counter()
    last_val_bpb, last_per_doc = _eval_static_val_bpb(
        model, my_val_wins, len(val_docs), val_doc_bytes_np, rope_cos, rope_sin, eos_id, eot_id, device, use_ddp
    )
    swa_used = False
    swa_val_bpb = last_val_bpb
    if enable_swa and getattr(opt, "swa_n", 0) >= 2:
        if opt.sync_swa_to_model(project_hyperball=True):
            swa_val_bpb, swa_per_doc = _eval_static_val_bpb(
                model, my_val_wins, len(val_docs), val_doc_bytes_np, rope_cos, rope_sin, eos_id, eot_id, device, use_ddp
            )
            swa_wins = float(np.mean(swa_per_doc < last_per_doc - 1e-6)) if len(last_per_doc) > 0 else 0.0
            if swa_val_bpb < last_val_bpb - 5e-5 and (swa_wins >= 0.50 or len(last_per_doc) <= 2):
                swa_used = True
                cur_val_bpb = swa_val_bpb
                cur_per_doc = swa_per_doc
            else:
                opt.sync_fp32_to_model(adam_snap=adam_snap_last)
                cur_val_bpb = last_val_bpb
                cur_per_doc = last_per_doc
        else:
            cur_val_bpb = last_val_bpb
            cur_per_doc = last_per_doc
    else:
        cur_val_bpb = last_val_bpb
        cur_per_doc = last_per_doc

    # Compile factored surface/morpheme channels into `model.embed.weight` once trunk weights are finalized!
    model.fold_surface_rows()
    model.mark_weights_dirty()
    swa_s = round(time.perf_counter() - t_s0, 2)

    # =========================================================================
    # Stage B: `W_down` + `chunk=256` 3TS Spherical+Conjugate DynEval on `val_docs`
    # =========================================================================
    t_s1 = time.perf_counter()
    blk_last = model.layers[-1] if len(model.layers) > 0 else None
    has_mlp_split = (blk_last is not None) and (blk_last.mlp_dim > 0)
    val_trunk_cache = _cache_trunk_features(
        model, my_val_wins, rope_cos, rope_sin, role_tbl, eos_id, eot_id, device,
        need_mlp_split=bool(enable_dyn_eval and has_mlp_split),
    )

    chosen_dyn_cfg = static_dyn_cfg
    dyn_cand_scores = {"static": round(cur_val_bpb, 6)}
    dyn_gain_bpb = 0.0
    dyn_win_rate = 0.0

    if enable_dyn_eval:
        cands = _build_dyneval_candidates(chunk_default, has_mlp_split=has_mlp_split)
        n_cand = len(cands)
        Wh0 = model.lm_head.weight.detach().float()
        doc_bits_mat = torch.zeros((n_cand, len(val_docs)), dtype=torch.float64, device=device)

        for c_idx, c_cfg in enumerate(cands):
            use_d_c = float(c_cfg.get("eta_down", 0.0)) > 0.0 and has_mlp_split
            for item in val_trunk_cache:
                f_sp = (
                    (item["x_mid"], item["act"], blk_last.w_down.weight, blk_last.post_mlp_layernorm, model.norm, blk_last.eps)
                    if use_d_c else None
                )
                h_st = None if use_d_c else item["h_static"]
                logits_full = M.dyn_logits_from_h_static(
                    Wh0, h_st, item["ids_1d"], item["w_tgt"], item["w_np"], item["reset_np"],
                    head_fisher, c_cfg, bij_lut=bij_lut, final_mlp_split=f_sp, return_h=False,
                )
                logits_q = logits_full.index_select(0, item["q_idx"])
                bits = float((F.cross_entropy(logits_q, item["tgt_q"], reduction="sum") / ln2).double().item())
                doc_bits_mat[c_idx, item["d_idx"]] += bits
                del logits_full

        if use_ddp:
            dist.all_reduce(doc_bits_mat, op=dist.ReduceOp.SUM)
        db_mat_np = doc_bits_mat.cpu().numpy()[:, valid_val_mask]
        cand_bpbs = (db_mat_np.sum(axis=1) / tot_val_bytes).tolist()
        cand_per_doc = db_mat_np / val_doc_bytes_np[valid_val_mask][None, :]
        dyn_cand_scores = {str(c.get("name", i)): round(cand_bpbs[i], 6) for i, c in enumerate(cands)}

        best_c = 0
        best_g = 0.0
        best_w = 0.0
        min_wr = 0.50 if len(cand_per_doc[0]) <= 3 else 0.56
        for c_idx in range(1, n_cand):
            g = cand_bpbs[0] - cand_bpbs[c_idx]
            wr = float(np.mean(cand_per_doc[c_idx] < cand_per_doc[0] - 1e-6))
            if g >= 0.00018 and wr >= min_wr and g > best_g:
                best_c = c_idx
                best_g = g
                best_w = wr
        if best_c > 0:
            chosen_dyn_cfg = dict(cands[best_c])
            cur_val_bpb = float(cand_bpbs[best_c])
            cur_per_doc = cand_per_doc[best_c]
            dyn_gain_bpb = float(best_g)
            dyn_win_rate = float(best_w)

    dyn_s = round(time.perf_counter() - t_s1, 2)

    # Materialize post-DynEval `(h_ptr, logits_q)` on `val` & `fit` windows, then free `val_trunk_cache`
    t_s2 = time.perf_counter()
    need_post_cache = bool(enable_pointer or enable_rendercopy)
    if need_post_cache and len(fit_wins) > 0:
        val_recs = _materialize_post_dyneval_windows(
            model, my_val_wins, rope_cos, rope_sin, role_tbl, bij_lut, head_fisher,
            chosen_dyn_cfg, eos_id, eot_id, tc_enter, tc_leave, device, pre_cached=val_trunk_cache,
        )
        del val_trunk_cache
        if shared_fallback:
            fit_recs = val_recs
        else:
            fit_recs = _materialize_post_dyneval_windows(
                model, my_fit_wins, rope_cos, rope_sin, role_tbl, bij_lut, head_fisher,
                chosen_dyn_cfg, eos_id, eot_id, tc_enter, tc_leave, device, pre_cached=None,
            )
    else:
        del val_trunk_cache
        val_recs, fit_recs = [], []

    # =========================================================================
    # Stage C: <tool_call>-Scoped 4-View LM-Guided `SessionPointer` on `fit_docs` -> `val_docs`
    # =========================================================================
    chosen_ptr = None
    ptr_info = {"status": "disabled"}
    if enable_pointer and need_post_cache and len(fit_wins) > 0:
        c_np, e0_np, e1_np, e2_np, e3_np = M.build_pointer_lut_tables(ctok, V)
        torch.manual_seed(1337)
        ptr = SessionPointer(
            D,
            torch.from_numpy(c_np),
            torch.from_numpy(e0_np),
            torch.from_numpy(e1_np),
            torch.from_numpy(e2_np),
            torch.from_numpy(e3_np),
            d_proj=pointer_d_proj,
        ).to(device=device, dtype=torch.float32)
        if use_ddp:
            for p in ptr.parameters():
                dist.broadcast(p.data, src=0)

        fit_active = []
        for rec in fit_recs:
            in_tc = rec["in_tc"]
            if bool(in_tc.any()):
                fit_active.append({
                    "ids_1d": rec["ids_1d"],
                    "pos_r": rec["pos_r"],
                    "h_ptr": rec["h_ptr"],
                    "q_tc": rec["q_idx"][in_tc],
                    "t_tc": rec["tgt_q"][in_tc],
                    "l_tc": rec["logits_q"][in_tc],
                })

        n_steps_ptr = 10 if smoke_mode else max(40, int(pointer_steps))
        eval_every_ptr = max(1, n_steps_ptr // 2) if smoke_mode else 40
        wins_per_step = 3 if not smoke_mode else 1
        queries_per_win = 256 if not smoke_mode else 64

        opt_ptr = torch.optim.AdamW(ptr.parameters(), lr=pointer_lr, betas=(0.9, 0.98), eps=1e-8, weight_decay=5e-3)
        rng_ptr = np.random.default_rng(1337 + rank * 9973)
        n_local_fit = len(fit_active)
        ptr_params = list(ptr.parameters())
        ptr_splits = [p.numel() for p in ptr_params]

        best_ptr_val = cur_val_bpb
        best_ptr_per_doc = cur_per_doc
        best_ptr_sd = None
        best_ptr_step = 0

        for step in range(1, n_steps_ptr + 1):
            ptr.train()
            prog = float(step - 1) / float(max(1, n_steps_ptr - 1))
            lr_p = pointer_lr * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt_ptr.param_groups:
                pg["lr"] = lr_p
            opt_ptr.zero_grad(set_to_none=True)

            loss_sum = sum(p.sum() * 0.0 for p in ptr_params)
            tok_cnt = torch.zeros((), dtype=torch.float32, device=device)
            if n_local_fit > 0:
                k_pick = min(wins_per_step, n_local_fit)
                idxs = rng_ptr.choice(n_local_fit, size=k_pick, replace=False)
                for wi in idxs:
                    item = fit_active[int(wi)]
                    q_tc = item["q_tc"]
                    t_tc = item["t_tc"]
                    l_tc = item["l_tc"]
                    nq = int(q_tc.numel())
                    if nq > queries_per_win:
                        sel_np = rng_ptr.choice(nq, size=queries_per_win, replace=False)
                        sel_np.sort()
                        sel = torch.from_numpy(sel_np).to(device=device, dtype=torch.long)
                        q_tc = q_tc.index_select(0, sel)
                        t_tc = t_tc.index_select(0, sel)
                        l_tc = l_tc.index_select(0, sel)
                    state = ptr.prepare(item["ids_1d"], item["h_ptr"], doc_pos=item["pos_r"])
                    nll_p, _ = ptr.step_batch(item["ids_1d"], item["h_ptr"], q_tc, l_tc, state, target=t_tc)
                    loss_sum = loss_sum + nll_p.sum()
                    tok_cnt = tok_cnt + float(t_tc.numel())

            if use_ddp:
                dist.all_reduce(tok_cnt, op=dist.ReduceOp.AVG)
            loss = loss_sum / tok_cnt.clamp_min(1.0)
            loss.backward()
            if use_ddp:
                flat_g = torch.cat([p.grad.reshape(-1) for p in ptr_params])
                dist.all_reduce(flat_g, op=dist.ReduceOp.AVG)
                for p, g_s in zip(ptr_params, flat_g.split(ptr_splits)):
                    p.grad.copy_(g_s.view_as(p))
            torch.nn.utils.clip_grad_norm_(ptr_params, 1.5)
            opt_ptr.step()

            if step % eval_every_ptr == 0 or step == n_steps_ptr:
                v_bpb, v_pdoc = _eval_pointer_val_bpb(ptr, val_recs, len(val_docs), val_doc_bytes_np, device, use_ddp)
                if v_bpb < best_ptr_val - 1e-6:
                    best_ptr_val = v_bpb
                    best_ptr_per_doc = v_pdoc
                    best_ptr_sd = copy.deepcopy(ptr.state_dict())
                    best_ptr_step = step

        del fit_active
        ptr_gain = cur_val_bpb - best_ptr_val
        ptr_wr = float(np.mean(best_ptr_per_doc < cur_per_doc - 1e-6)) if len(cur_per_doc) > 0 else 0.0
        min_ptr_wr = 0.50 if len(cur_per_doc) <= 3 else 0.55
        if (not shared_fallback) and best_ptr_sd is not None and ptr_gain >= 0.00010 and ptr_wr >= min_ptr_wr:
            ptr.load_state_dict(best_ptr_sd)
            ptr.eval()
            chosen_ptr = ptr
            cur_val_bpb = best_ptr_val
            cur_per_doc = best_ptr_per_doc
            ptr_status = "accepted"
        else:
            chosen_ptr = None
            ptr_status = "rejected_shared_split" if shared_fallback else "kept_base"

        ptr_info = {
            "status": ptr_status,
            "best_step": int(best_ptr_step),
            "val_bpb": round(best_ptr_val, 6),
            "gain_bpb": round(ptr_gain, 6),
            "win_rate": round(ptr_wr, 3),
            "fit_s": round(time.perf_counter() - t_s2, 2),
        }

    # Materialize `stage_c_logits_q` on `val_recs` & `fit_recs` and free `h_ptr` before Stage D!
    t_s3 = time.perf_counter()
    if enable_rendercopy and need_post_cache and len(fit_wins) > 0:
        seen_ids = set()
        for rec_list in (val_recs, fit_recs):
            for rec in rec_list:
                if id(rec) in seen_ids:
                    continue
                seen_ids.add(id(rec))
                if chosen_ptr is not None and bool(rec["in_tc"].any()):
                    with torch.no_grad():
                        state = chosen_ptr.prepare(rec["ids_1d"], rec["h_ptr"], doc_pos=rec["pos_r"])
                        out_q = rec["logits_q"].clone()
                        tc_rows = torch.nonzero(rec["in_tc"], as_tuple=False).flatten()
                        for s0 in range(0, int(tc_rows.numel()), 512):
                            r_sub = tc_rows[s0 : s0 + 512]
                            q_sub = rec["q_idx"].index_select(0, r_sub)
                            l_sub = rec["logits_q"].index_select(0, r_sub)
                            out_q[r_sub] = chosen_ptr.step_batch(
                                rec["ids_1d"], rec["h_ptr"], q_sub, l_sub, state, target=None
                            ).to(torch.bfloat16)
                        rec["stage_c_logits_q"] = out_q
                else:
                    rec["stage_c_logits_q"] = rec["logits_q"]
                rec["h_ptr"] = None
                rec["logits_q"] = None

    # =========================================================================
    # Stage D: Completed-Span `RenderedCopy` (`Bonus`) on `fit_docs` -> `val_docs`
    # =========================================================================
    chosen_rc = None
    rc_info = {"status": "disabled"}
    if enable_rendercopy and need_post_cache and len(fit_wins) > 0:
        val_rc_items = _prepare_rendercopy_features(val_recs, ctok, eos_id, V, device)
        fit_rc_items = val_rc_items if shared_fallback else _prepare_rendercopy_features(fit_recs, ctok, eos_id, V, device)

        n_fit_rc_tot = torch.tensor(float(sum(int(it["lp_tgt"].numel()) for it in fit_rc_items)), dtype=torch.float64, device=device)
        if use_ddp:
            dist.all_reduce(n_fit_rc_tot, op=dist.ReduceOp.SUM)
        tot_rc_rows = int(n_fit_rc_tot.item())

        if tot_rc_rows > 0:
            torch.manual_seed(2026 + 0)
            rc_net = RC.Bonus().to(device=device, dtype=torch.float32)
            if use_ddp:
                for p in rc_net.parameters():
                    dist.broadcast(p.data, src=0)

            n_steps_rc = 12 if smoke_mode else max(40, int(rendercopy_steps))
            eval_every_rc = max(1, n_steps_rc // 2) if smoke_mode else 40
            opt_rc = torch.optim.AdamW(rc_net.parameters(), lr=rendercopy_lr, betas=(0.9, 0.98), eps=1e-8, weight_decay=1e-3)

            best_rc_val = cur_val_bpb
            best_rc_per_doc = cur_per_doc
            best_rc_sd = None
            best_rc_step = 0

            for step in range(1, n_steps_rc + 1):
                rc_net.train()
                prog = float(step - 1) / float(max(1, n_steps_rc - 1))
                lr_r = rendercopy_lr * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                for pg in opt_rc.param_groups:
                    pg["lr"] = lr_r
                opt_rc.zero_grad(set_to_none=True)

                delta_sum = sum(p.sum() * 0.0 for p in rc_net.parameters())
                for it in fit_rc_items:
                    delta_sum = delta_sum + _rc_exact_delta_nats(rc_net, it)
                loss_rc = delta_sum / max(1.0, float(tot_rc_rows) / float(max(1, world)))
                loss_rc.backward()
                if use_ddp:
                    for p in rc_net.parameters():
                        if p.grad is not None:
                            dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
                torch.nn.utils.clip_grad_norm_(rc_net.parameters(), 1.0)
                opt_rc.step()

                if step % eval_every_rc == 0 or step == n_steps_rc:
                    rc_net.eval()
                    doc_delta_bits = torch.zeros(len(val_docs), dtype=torch.float64, device=device)
                    with torch.no_grad():
                        for it in val_rc_items:
                            db = float((_rc_exact_delta_nats(rc_net, it) / ln2).double().item())
                            doc_delta_bits[it["d_idx"]] += db
                    if use_ddp:
                        dist.all_reduce(doc_delta_bits, op=dist.ReduceOp.SUM)
                    dd_np = doc_delta_bits.cpu().numpy()[valid_val_mask]
                    v_bpb_rc = cur_val_bpb + float(dd_np.sum() / tot_val_bytes)
                    v_pdoc_rc = cur_per_doc + (dd_np / val_doc_bytes_np[valid_val_mask])
                    if v_bpb_rc < best_rc_val - 1e-6:
                        best_rc_val = v_bpb_rc
                        best_rc_per_doc = v_pdoc_rc
                        best_rc_sd = copy.deepcopy(rc_net.state_dict())
                        best_rc_step = step

            rc_gain = cur_val_bpb - best_rc_val
            rc_wr = float(np.mean(best_rc_per_doc < cur_per_doc - 1e-6)) if len(cur_per_doc) > 0 else 0.0
            min_rc_wr = 0.50 if len(cur_per_doc) <= 3 else 0.55
            if (not shared_fallback) and best_rc_sd is not None and rc_gain >= 0.00008 and rc_wr >= min_rc_wr:
                rc_net.load_state_dict(best_rc_sd)
                rc_net.eval()
                chosen_rc = rc_net
                cur_val_bpb = best_rc_val
                cur_per_doc = best_rc_per_doc
                rc_status = "accepted"
            else:
                chosen_rc = None
                rc_status = "rejected_shared_split" if shared_fallback else "kept_base"

            rc_info = {
                "status": rc_status,
                "best_step": int(best_rc_step),
                "tot_rc_rows": int(tot_rc_rows),
                "val_bpb": round(best_rc_val, 6),
                "gain_bpb": round(rc_gain, 6),
                "win_rate": round(rc_wr, 3),
                "fit_s": round(time.perf_counter() - t_s3, 2),
            }
        else:
            rc_info = {"status": "zero_rc_candidates", "fit_s": round(time.perf_counter() - t_s3, 2)}

    del val_recs, fit_recs
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # =========================================================================
    # Final Joint Causality Verification across `(DynEval + Pointer + RenderedCopy)`
    # =========================================================================
    cau_ok = torch.ones((), dtype=torch.int32, device=device)
    cau_diff = 0.0
    if rank == 0:
        # In smoke mode, also verify an active `wdown+3ts` config + `SessionPointer` + `RenderedCopy` directly!
        if smoke_mode:
            smoke_dyn = _build_dyneval_candidates(chunk_default, has_mlp_split=has_mlp_split)[-1]
            c_np, e0_np, e1_np, e2_np, e3_np = M.build_pointer_lut_tables(ctok, V)
            smoke_ptr = SessionPointer(
                D, torch.from_numpy(c_np), torch.from_numpy(e0_np), torch.from_numpy(e1_np),
                torch.from_numpy(e2_np), torch.from_numpy(e3_np), d_proj=pointer_d_proj,
            ).to(device=device, dtype=torch.float32).eval()
            smoke_rc = RC.Bonus().to(device=device, dtype=torch.float32).eval()
            cau_diff = verify_full_stack_causality(
                model, ctok, device, seq_len, smoke_dyn, head_fisher, smoke_ptr, smoke_rc
            )
        cau_chosen = verify_full_stack_causality(
            model, ctok, device, seq_len, chosen_dyn_cfg, head_fisher, chosen_ptr, chosen_rc
        )
        cau_diff = max(cau_diff, cau_chosen)
        if not (math.isfinite(cau_diff) and cau_diff <= 1e-4):
            cau_ok.zero_()

    if use_ddp:
        dist.broadcast(cau_ok, src=0)
    if int(cau_ok.item()) == 0:
        chosen_dyn_cfg = static_dyn_cfg
        chosen_ptr = None
        chosen_rc = None

    summary = {
        "n_fit_docs": len(fit_docs),
        "n_val_docs": len(val_docs),
        "n_valid_val_docs": n_valid_val_docs,
        "val_arg_bytes": int(round(tot_val_bytes)),
        "last_static_val_bpb": round(last_val_bpb, 6),
        "swa_static_val_bpb": round(swa_val_bpb, 6),
        "swa_used": bool(swa_used),
        "swa_n": int(getattr(opt, "swa_n", 0)),
        "swa_s": swa_s,
        "dyn_eval": {
            "chosen": str(chosen_dyn_cfg.get("name", "static")),
            "gain_bpb": round(dyn_gain_bpb, 6),
            "win_rate": round(dyn_win_rate, 3),
            "cand_scores": dyn_cand_scores,
            "cal_s": dyn_s,
        },
        "pointer": ptr_info,
        "rendercopy": rc_info,
        "final_val_bpb": round(cur_val_bpb, 6),
        "total_post_gain_bpb": round(last_val_bpb - cur_val_bpb, 6),
        "causal_max_diff": float(cau_diff),
        "total_post_s": round(time.perf_counter() - t0, 2),
    }
    if was_training:
        model.train()
    return head_fisher, chosen_dyn_cfg, chosen_ptr, chosen_rc, summary
