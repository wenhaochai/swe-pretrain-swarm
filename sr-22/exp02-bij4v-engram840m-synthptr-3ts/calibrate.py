"""Fast distributed holdout calibration for Joint (3TS Krause-RMS Spherical Head DynEval + 5-View Pointer + RenderCopy)."""
import math
import time
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from nanotb import bpb
from nanotb.score import assistant_spans, model_output_mask, span_bytes, tool_args_spans, tool_call_spans
import model as M
from pointer import call_positions
import rendercopy as R


def _build_candidates(smoke_mode: bool):
    static_cfg = {"name": "static_ptr", "enabled": False, "lr_head": 0.0, "chunk": 256}
    cands = [
        static_cfg,
        {
            "name": "3ts_512_fast_conj",
            "enabled": True,
            "head_mode": "sph_multits",
            "chunk": 512,
            "eta_ultra": 0.30,
            "eta_fast": 0.42,
            "eta_slow": 0.18,
            "dec_ultra": 0.50,
            "dec_fast": 0.16,
            "dec_slow": 0.015,
            "max_rel_tan": 0.30,
            "gamma_conj": 0.14,
            "gamma_neg": 1.0,
            "r0_pow": 1.0,
        },
        {
            "name": "3ts_256_bal_conj",
            "enabled": True,
            "head_mode": "sph_multits",
            "chunk": 256,
            "eta_ultra": 0.26,
            "eta_fast": 0.36,
            "eta_slow": 0.15,
            "dec_ultra": 0.42,
            "dec_fast": 0.12,
            "dec_slow": 0.010,
            "max_rel_tan": 0.30,
            "gamma_conj": 0.14,
            "gamma_neg": 1.0,
            "r0_pow": 1.0,
        },
        {
            "name": "2ts_256_mid",
            "enabled": True,
            "head_mode": "sph_multits",
            "chunk": 256,
            "eta_ultra": 0.0,
            "eta_fast": 0.40,
            "eta_slow": 0.14,
            "dec_fast": 0.12,
            "dec_slow": 0.010,
            "max_rel_tan": 0.28,
            "gamma_conj": 0.0,
            "gamma_neg": 1.0,
            "r0_pow": 1.0,
        },
        {
            "name": "3ts_256_tilt_conj",
            "enabled": True,
            "head_mode": "sph_multits",
            "chunk": 256,
            "eta_ultra": 0.30,
            "eta_fast": 0.36,
            "eta_slow": 0.15,
            "dec_ultra": 0.42,
            "dec_fast": 0.12,
            "dec_slow": 0.010,
            "max_rel_tan": 0.30,
            "gamma_conj": 0.14,
            "gamma_neg": 0.72,
            "r0_pow": 0.90,
        },
        {
            "name": "3ts_128_mid_conj",
            "enabled": True,
            "head_mode": "sph_multits",
            "chunk": 128,
            "eta_ultra": 0.34,
            "eta_fast": 0.34,
            "eta_slow": 0.14,
            "dec_ultra": 0.28,
            "dec_fast": 0.065,
            "dec_slow": 0.005,
            "max_rel_tan": 0.30,
            "gamma_conj": 0.14,
            "gamma_neg": 1.0,
            "r0_pow": 1.0,
        },
    ]
    if smoke_mode:
        return [cands[0], cands[2], cands[5]]
    return cands


@torch.no_grad()
def _score_window_nll(
    logits_full: torch.Tensor,
    y_t: torch.Tensor,
    h_static: torch.Tensor,
    idx_call: torch.Tensor,
    idx_noncall: torch.Tensor,
    pointer,
    ptr_state,
) -> float:
    nll_sum = 0.0
    if idx_noncall.numel() > 0:
        lg_nc = logits_full.index_select(0, idx_noncall)
        nll_sum += float(F.cross_entropy(lg_nc, y_t.index_select(0, idx_noncall + 1), reduction="sum").item())
    if idx_call.numel() > 0:
        if pointer is not None and ptr_state is not None:
            for ix in idx_call.split(256):
                lm = logits_full.index_select(0, ix)
                tgt = y_t.index_select(0, ix + 1)
                nll, _ = pointer(y_t, h_static, ix, lm, ptr_state, target=tgt)
                nll_sum += float(nll.sum().item())
        else:
            lg_c = logits_full.index_select(0, idx_call)
            nll_sum += float(F.cross_entropy(lg_c, y_t.index_select(0, idx_call + 1), reduction="sum").item())
    return nll_sum


def calibrate_dynamic_eval(
    model,
    ctok,
    head_fisher,
    holdout_texts,
    seq_len: int,
    dyn_chunk: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    smoke_mode: bool = False,
    pointer=None,
    enable_dyn: bool = True,
    enable_rendercopy: bool = True,
    wall_lambda: float = 0.00008,
):
    t0 = time.perf_counter()
    static_cfg = {"enabled": False, "lr_head": 0.0}
    n_docs = len(holdout_texts)
    if n_docs == 0:
        return static_cfg, {"status": "no_holdout_docs", "cal_s": 0.0}

    wrap = M._M(model, ctok, device, seq_len, dyn_cfg=static_cfg, head_fisher=head_fisher)
    if pointer is not None:
        wrap.pointer = pointer
    enter_id = ctok.token_to_id("<tool_call>")
    leave_id = ctok.token_to_id("</tool_call>")
    eos_id = int(wrap.eos_id)
    eot_id = int(wrap.eot_id)
    Wh0 = model.lm_head.weight.detach().float()
    W_dt = model.lm_head.weight.detach()
    ln2 = math.log(2.0)

    cands = _build_candidates(smoke_mode) if enable_dyn else [
        {"name": "static_ptr", "enabled": False, "lr_head": 0.0, "chunk": 256}
    ]
    n_cand = len(cands)

    # Row 0..n_cand-1: candidate + pointer; extra diagnostic row `n_cand`: static LM WITHOUT pointer!
    doc_nll = torch.zeros((n_cand + 1, n_docs), dtype=torch.float64, device=device)
    doc_bytes = torch.zeros((n_docs,), dtype=torch.float64, device=device)
    cand_sec = torch.zeros((n_cand,), dtype=torch.float64, device=device)

    cached_wins = []
    with torch.no_grad():
        L_win = bpb.window_len(wrap)
        for d in range(rank, n_docs, world):
            txt = holdout_texts[d]
            if not txt:
                continue
            if smoke_mode and len(txt) > seq_len * 24:
                txt = txt[: seq_len * 24]
            ids_list = wrap.tokenize(txt)
            if len(ids_list) < 8:
                continue
            offs_np = np.asarray(wrap.token_offsets(txt), dtype=np.int64)
            spans = tool_args_spans(txt, tool_call_spans(txt, assistant_spans(txt)))
            a_bytes = span_bytes(txt, spans)
            if a_bytes <= 0 or offs_np.shape[0] != len(ids_list):
                continue
            mask = model_output_mask(txt, offs_np, spans)
            doc_bytes[d] = float(a_bytes)
            part = int(d % 5 == 0)

            for lo, hi, prev, prepend in bpb.plan(len(ids_list), L_win, wrap.bos_id, ids_list[0]):
                if prepend:
                    y = [int(wrap.bos_id)] + ids_list[lo:hi]
                    sf = (prev - lo) + 1
                    w_mask = np.concatenate([np.zeros(1, dtype=bool), mask[lo:hi]])
                else:
                    y = ids_list[lo:hi]
                    sf = max(1, prev - lo)
                    w_mask = mask[lo:hi]

                # Pred position `z` predicts target `z + 1`, scored iff `z + 1 >= sf` and `w_mask[z + 1]`
                rel_tgt = np.flatnonzero(w_mask[sf:]) + sf
                if rel_tgt.size == 0:
                    continue
                idx_np = rel_tgt - 1
                T_w = len(y)
                y_t = torch.as_tensor(y, dtype=torch.long, device=device)
                cu, _, pos_ids, dk = M.doc_boundaries_and_pos(y_t[None], eos_id=eos_id)
                cos = wrap._rope[0].index_select(0, pos_ids)
                sin = wrap._rope[1].index_select(0, pos_ids)
                lp = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
                sl = (~dk) | (y_t == eot_id) if eot_id >= 0 else (~dk)
                h_st = model.hidden(y_t, cos, sin, dk, cu, max(1, T_w), log_pos=lp, sink_local=sl)

                w_np, reset_np = M.compute_causal_role_and_reset(y, wrap._role_tbl, w_think_ident=0.12)
                w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
                idx_t = torch.as_tensor(idx_np, dtype=torch.long, device=device)
                all_ix = call_positions(y_t, enter_id, leave_id, eot_id)
                in_call = torch.isin(idx_t, all_ix)
                idx_call = idx_t[in_call]
                idx_noncall = idx_t[~in_call]
                ptr_state = pointer.prepare(y_t, h_st) if (pointer is not None and idx_call.numel() > 0) else None

                static_lm = torch.empty((T_w, Wh0.shape[0]), dtype=torch.float32, device=device)
                w_cast = W_dt.to(h_st.dtype)
                for i0 in range(0, T_w, 4096):
                    static_lm[i0 : i0 + 4096] = (h_st[i0 : i0 + 4096] @ w_cast.t()).float()

                # Diagnostic row `n_cand`: pure static LM without pointer
                lg_raw = static_lm.index_select(0, idx_t)
                doc_nll[n_cand, d] += float(
                    F.cross_entropy(lg_raw, y_t.index_select(0, idx_t + 1), reduction="sum").item()
                )
                # Candidate 0: static LM + 5-view pointer
                doc_nll[0, d] += _score_window_nll(
                    static_lm, y_t, h_st, idx_call, idx_noncall, pointer, ptr_state
                )

                cached_wins.append(
                    (d, part, y, y_t, h_st, w_np, reset_np, w_tgt, idx_t, idx_call, idx_noncall, all_ix, ptr_state, static_lm)
                )

        # Evaluate 2TS/3TS Spherical Head DynEval candidates stacked with 5-View Pointer
        for ci in range(1, n_cand):
            ccfg = cands[ci]
            if device.type == "cuda":
                torch.cuda.synchronize()
            tc0 = time.perf_counter()
            for (d, _, _, y_t, h_st, w_np, reset_np, w_tgt, _, idx_call, idx_noncall, _, ptr_state, _) in cached_wins:
                dyn_lm = M.dyn_logits_from_h_static(
                    Wh0, h_st, y_t, w_tgt, w_np, reset_np, wrap.head_fisher, ccfg, bij_lut=wrap._bij_lut
                )
                doc_nll[ci, d] += _score_window_nll(
                    dyn_lm, y_t, h_st, idx_call, idx_noncall, pointer, ptr_state
                )
            if device.type == "cuda":
                torch.cuda.synchronize()
            cand_sec[ci] = time.perf_counter() - tc0

    if use_ddp and world > 1:
        dist.all_reduce(doc_nll, op=dist.ReduceOp.SUM)
        dist.all_reduce(doc_bytes, op=dist.ReduceOp.SUM)
        dist.all_reduce(cand_sec, op=dist.ReduceOp.MAX)

    valid_doc_mask = doc_bytes > 0
    n_valid_docs = int(valid_doc_mask.sum().item())
    tot_bytes = max(1.0, float(doc_bytes.sum().item()))
    static_lm_bpb = float(doc_nll[n_cand].sum().item()) / (tot_bytes * ln2)
    static_ptr_bpb = float(doc_nll[0].sum().item()) / (tot_bytes * ln2)

    # Estimate dev scoring overhead (`~500` dev docs vs `n_valid_docs` holdout docs across 8 GPUs)
    scale_to_dev = 500.0 / max(1.0, float(n_valid_docs))
    best_ci = 0
    best_obj = static_ptr_bpb
    cand_rows = []
    per_doc_base = doc_nll[0, valid_doc_mask]

    for ci, ccfg in enumerate(cands):
        bpb_i = float(doc_nll[ci].sum().item()) / (tot_bytes * ln2)
        est_dev_s = float(cand_sec[ci].item()) * scale_to_dev if ci > 0 else 0.0
        wins = int((doc_nll[ci, valid_doc_mask] < per_doc_base - 1e-6).sum().item()) if (ci > 0 and n_valid_docs > 0) else 0
        win_frac = wins / max(1, n_valid_docs)
        obj_i = bpb_i + float(wall_lambda) * est_dev_s
        cand_rows.append({
            "name": ccfg["name"],
            "chunk": int(ccfg.get("chunk", 0)),
            "bpb": round(bpb_i, 6),
            "delta_vs_ptr": round(bpb_i - static_ptr_bpb, 6),
            "win_docs": f"{wins}/{n_valid_docs}",
            "est_extra_dev_s": round(est_dev_s, 2),
            "obj": round(obj_i, 6),
        })
        min_gain = -0.0001 if smoke_mode else -0.0004
        min_win = 0.50 if smoke_mode else 0.60
        if ci > 0 and (bpb_i - static_ptr_bpb) <= min_gain and win_frac >= min_win and obj_i < best_obj:
            best_ci = ci
            best_obj = obj_i

    chosen_cfg = dict(cands[best_ci])
    chosen_name = chosen_cfg.pop("name", "static_ptr")
    causal_diff = 0.0
    if chosen_cfg.get("enabled", False):
        if rank == 0:
            w_chk = M._M(model, ctok, device, seq_len, dyn_cfg=chosen_cfg, head_fisher=head_fisher)
            if pointer is not None:
                w_chk.pointer = pointer
            g = torch.Generator().manual_seed(4242)
            T_chk = min(int(seq_len), max(int(chosen_cfg.get("chunk", 256)) * 3 + 53, 512))
            V = int(model.c["vocab"])
            x = torch.randint(0, max(2, V - 8), (1, T_chk), generator=g, dtype=torch.long)
            if T_chk > 96:
                x[0, T_chk // 3] = eos_id
            y_pert = x.clone()
            cut = T_chk // 2 + 17
            y_pert[:, cut:] = torch.randint(0, max(2, V - 8), (1, T_chk - cut), generator=g, dtype=torch.long)
            causal_diff = float((w_chk.logits(x)[:, :cut] - w_chk.logits(y_pert)[:, :cut]).abs().max().item())
        chk_t = torch.tensor([causal_diff], dtype=torch.float64, device=device)
        if use_ddp and world > 1:
            dist.broadcast(chk_t, src=0)
        causal_diff = float(chk_t.item())
        if causal_diff > 1e-4 or math.isnan(causal_diff):
            chosen_cfg = {"enabled": False, "lr_head": 0.0}
            chosen_name = "static_ptr_fallback_causality"
            best_ci = 0

    best_ptr_dyn_bpb = float(doc_nll[best_ci].sum().item()) / (tot_bytes * ln2)

    # Optional RenderCopy calibration on top of the winning `(chosen_cfg + pointer)` logits
    rc_info = {"enabled": False}
    if enable_rendercopy and not smoke_mode and n_valid_docs >= 5:
        samples = [[], []]
        rc_totals = np.zeros((2, 2), dtype=np.float64)
        with torch.no_grad():
            for (d, part, y, y_t, h_st, w_np, reset_np, w_tgt, idx_t, _, _, all_ix, ptr_state, static_lm) in cached_wins:
                rc_totals[part, 1] = float(doc_bytes[d].item())
                p, c, f = R.candidates(y, ctok)
                idx_np = idx_t.cpu().numpy()
                sel = np.isin(p, idx_np)
                p, c, f = p[sel], c[sel], f[sel]
                if len(p) == 0:
                    continue
                base_lm = (
                    M.dyn_logits_from_h_static(
                        Wh0, h_st, y_t, w_tgt, w_np, reset_np, wrap.head_fisher, chosen_cfg, bij_lut=wrap._bij_lut
                    )
                    if best_ci > 0
                    else static_lm.clone()
                )
                p_t = torch.as_tensor(p, dtype=torch.long, device=device)
                lg = base_lm.index_select(0, p_t)
                if pointer is not None and ptr_state is not None:
                    p_in_call = torch.isin(p_t, all_ix)
                    if bool(p_in_call.any()):
                        sub_pos = torch.nonzero(p_in_call).flatten()
                        for s_chunk in sub_pos.split(256):
                            q_pos = p_t.index_select(0, s_chunk)
                            lg[s_chunk] = pointer(y_t, h_st, q_pos, lg.index_select(0, s_chunk), ptr_state)
                for i0 in range(0, len(p), 512):
                    slc = slice(i0, min(i0 + 512, len(p)))
                    z = p_t[slc]
                    ck = torch.as_tensor(c[slc], dtype=torch.long, device=device)
                    fk = torch.as_tensor(f[slc], dtype=torch.float32, device=device)
                    lg_c = lg[slc]
                    g_feat, lse, _ = R.enrich(lg_c, ck, fk)
                    tgt = y_t[z + 1, None]
                    ll = lg_c.gather(1, tgt) - lse
                    hit = (ck == tgt) & (fk[:, :, 0] != 0)
                    samples[part].append((g_feat.cpu(), ll.cpu(), hit.cpu()))

        def _flatten(rows):
            return tuple(torch.cat(v) for v in zip(*rows)) if rows else None

        local_pkg = (_flatten(samples[0]), _flatten(samples[1]), rc_totals)
        all_pkgs = [None] * world
        if use_ddp and world > 1:
            dist.all_gather_object(all_pkgs, local_pkg)
        else:
            all_pkgs = [local_pkg]

        if rank == 0:
            tr_rc = _flatten([s[0] for s in all_pkgs if s[0] is not None])
            va_rc = _flatten([s[1] for s in all_pkgs if s[1] is not None])
            val_bytes = float(sum(doc_bytes[i].item() for i in range(n_docs) if i % 5 == 0))
            if tr_rc is not None and va_rc is not None and val_bytes > 0:
                data = tuple(v.to(device) for v in tr_rc)
                valid = tuple(v.to(device) for v in va_rc)
                net = R.Bonus().to(device)
                opt_rc = torch.optim.AdamW(net.parameters(), lr=0.006, weight_decay=0.01)

                def _rc_cost(features, ll, hit):
                    b = net(features)
                    return torch.log1p(torch.exp(b).sum(1)) - torch.log1p(
                        (torch.exp((b - ll).clamp(max=50.0)) * hit).sum(1)
                    )

                with torch.enable_grad():
                    for _ in range(320):
                        ind = torch.randint(len(data[0]), (min(512, len(data[0])),), device=device)
                        loss_rc = _rc_cost(*(v[ind] for v in data)).mean()
                        opt_rc.zero_grad(set_to_none=True)
                        loss_rc.backward()
                        opt_rc.step()
                with torch.no_grad():
                    gain_nats = -sum(
                        _rc_cost(*(v[i : i + 1024] for v in valid)).sum().item()
                        for i in range(0, len(valid[0]), 1024)
                    )
                val_gain_bpb = gain_nats / (max(1.0, val_bytes) * ln2)
                rc_enabled = val_gain_bpb >= 0.0005
                rc_info = {
                    "enabled": bool(rc_enabled),
                    "val_gain_bpb": round(val_gain_bpb, 6),
                    "fit_positions": int(len(data[0])),
                    "val_positions": int(len(valid[0])),
                }
                if rc_enabled:
                    chosen_cfg["bonus"] = {k: v.detach().cpu().tolist() for k, v in net.state_dict().items()}

    if use_ddp and world > 1:
        pkg_out = [chosen_cfg, rc_info] if rank == 0 else [None, None]
        dist.broadcast_object_list(pkg_out, src=0)
        chosen_cfg, rc_info = pkg_out[0], pkg_out[1]

    cal_s = round(time.perf_counter() - t0, 2)
    info = {
        "status": "ok",
        "chosen": chosen_name,
        "holdout_docs": n_valid_docs,
        "holdout_arg_bytes": int(round(tot_bytes)),
        "static_lm_bpb": round(static_lm_bpb, 6),
        "static_5view_ptr_bpb": round(static_ptr_bpb, 6),
        "ptr_gain_bpb": round(static_ptr_bpb - static_lm_bpb, 6),
        "joint_dyneval_ptr_bpb": round(best_ptr_dyn_bpb, 6),
        "dyneval_gain_over_ptr_bpb": round(best_ptr_dyn_bpb - static_ptr_bpb, 6),
        "causal_max_diff": round(causal_diff, 8),
        "rendercopy": rc_info,
        "candidates": cand_rows,
        "cal_s": cal_s,
    }
    if rank == 0:
        print(
            f"[calibrate] docs={n_valid_docs} bytes={int(round(tot_bytes))} "
            f"static_lm={static_lm_bpb:.5f} -> +5view_ptr={static_ptr_bpb:.5f} ({static_ptr_bpb - static_lm_bpb:+.5f}) "
            f"-> +{chosen_name}={best_ptr_dyn_bpb:.5f} ({best_ptr_dyn_bpb - static_ptr_bpb:+.5f}) "
            f"rc={rc_info} causal_diff={causal_diff:.2e} cal_s={cal_s:.2f}s",
            flush=True,
        )
    return chosen_cfg, info
