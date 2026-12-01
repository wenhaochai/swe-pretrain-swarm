"""In-clock unseen-repo holdout calibration of shared-tokenizer diverse ensemble weights, temperatures,
and post-ensemble JSON-rendered copy bonus (`rendercopy.Bonus`, `sr-45/scaled-pointer-stack@336b80fc`).

Computes exact per-member `log P_k(y_t | x_{<t}; T)` at scored `tool_args` positions across all 8 GPUs
(window-level longest-first sharding, loading only one member at a time to keep peak VRAM tiny),
solves for optimal `(weights, temps)` via exact `logsumexp_k(log w_k + log P_k(y_t; T_k))`, then fits
and strictly document-level validates `rendercopy.Bonus` on top of the exact ensemble log-probs with
zero extra trunk forward passes.
"""
import gc
import json
import math
import os
import time
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from nanotb.score import assistant_spans, model_output_mask, span_bytes, tool_args_spans, tool_call_spans
import model as M
import rendercopy as RC

TEMPS = (0.88, 0.92, 0.96, 1.00, 1.04, 1.08)


def _eval_mixture_bpb(logp_all: torch.Tensor, weights: list, temp_idx: list, total_bytes: float) -> float:
    """Exact holdout `tool_args` BPB for `(weights, temp_idx)` given `logp_all [K, N, nT]`."""
    K = logp_all.shape[0]
    terms = []
    for k in range(K):
        w_k = float(weights[k])
        if w_k > 1e-9:
            terms.append(logp_all[k, :, temp_idx[k]] + math.log(w_k))
    mix_lp = torch.logsumexp(torch.stack(terms, dim=0), dim=0)
    return float(-mix_lp.double().sum().item() / (max(1.0, total_bytes) * math.log(2.0)))


def _verify_saved_ensemble(out_dir: str, device: torch.device, seq_len: int):
    """Verify strict prefix-perturbation causality and exact statelessness of `M.load(out_dir)`."""
    ens = M.load(out_dir, device)
    T_chk = min(int(seq_len), 512)
    g = torch.Generator().manual_seed(404404)
    V = int(ens.tok.vocab_size)
    x = torch.randint(0, max(2, V - 16), (1, T_chk), generator=g, dtype=torch.long)
    eos_id = getattr(ens.tok, "eos_id", None)
    if eos_id is not None and T_chk > 96:
        x[0, T_chk // 3] = int(eos_id)
    tr_s = ens.tok.token_to_id("<tool_response>")
    tr_e = ens.tok.token_to_id("</tool_response>")
    enter_tc = ens.tok.token_to_id("<tool_call>")
    if tr_s is not None and tr_e is not None and T_chk > 96:
        x[0, 4] = int(tr_s)
        x[0, 28] = int(tr_e)
    if enter_tc is not None and enter_tc >= 0 and T_chk > 64:
        x[0, 32] = int(enter_tc)
        x[0, T_chk // 3 + 8] = int(enter_tc)

    lx1 = ens.logits(x)
    x_other = torch.randint(0, max(2, V - 16), (1, T_chk), generator=g, dtype=torch.long)
    if enter_tc is not None and enter_tc >= 0 and T_chk > 64:
        x_other[0, 10] = int(enter_tc)
    _ = ens.logits(x_other)
    lx2 = ens.logits(x)
    stateless_diff = float((lx1 - lx2).abs().max().item())

    max_cau = 0.0
    for cut in (T_chk // 2 + 13, min(T_chk - 8, 256)):
        if cut <= 16 or cut >= T_chk:
            continue
        y = x.clone()
        y[:, cut:] = torch.randint(0, max(2, V - 16), (1, T_chk - cut), generator=g, dtype=torch.long)
        ly = ens.logits(y)[:, :cut]
        d = float((lx1[:, :cut] - ly).abs().max().item())
        if d > max_cau:
            max_cau = d
    del ens
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return max_cau, stateless_diff


def _fit_render_bonus_on_ensemble(
    rc_feats_all: torch.Tensor,
    rc_hit_all: torch.Tensor,
    rc_doc_all: torch.Tensor,
    rc_lp_cands_all: list,
    rc_lp_tgt_all: list,
    rc_lp_max_all: list,
    weights: list,
    best_ti: list,
    doc_bytes: dict,
    device: torch.device,
    smoke_mode: bool = False,
):
    """Fit and strictly document-level validate `RC.Bonus` on exact ensemble log-probs."""
    n_rc = int(rc_feats_all.shape[0])
    if n_rc < 16:
        return None, {"status": "too_few_positions", "n_rc": n_rc}

    K_m = len(weights)
    t_cands, t_tgt, t_max = [], [], []
    for k in range(K_m):
        w_k = float(weights[k])
        if w_k > 1e-9:
            lw = math.log(w_k)
            ti = int(best_ti[k])
            t_cands.append(rc_lp_cands_all[k][:, :, ti].float() + lw)
            t_tgt.append(rc_lp_tgt_all[k][:, ti].float() + lw)
            t_max.append(rc_lp_max_all[k][:, ti].float() + lw)

    ens_lp_cands = torch.logsumexp(torch.stack(t_cands, dim=0), dim=0)  # [N_rc, K]
    ens_lp_tgt = torch.logsumexp(torch.stack(t_tgt, dim=0), dim=0)      # [N_rc]
    ens_lp_max = torch.logsumexp(torch.stack(t_max, dim=0), dim=0)      # [N_rc]

    g_all = torch.cat(
        [
            rc_feats_all.float(),
            (ens_lp_cands.clamp(min=-24.0) / 6.0)[:, :, None],
            (ens_lp_max / 3.0)[:, None, None].expand(-1, RC.K, -1),
        ],
        dim=2,
    )

    uniq_docs = sorted(set(int(d) for d in rc_doc_all.tolist()))
    if len(uniq_docs) < 2:
        return None, {"status": "too_few_docs", "n_docs": len(uniq_docs)}

    val_docs = set(d for i, d in enumerate(uniq_docs) if (i % 4 == 0))
    if len(val_docs) == len(uniq_docs):
        val_docs = {uniq_docs[0]}
    is_val = torch.tensor([int(d) in val_docs for d in rc_doc_all.tolist()], dtype=torch.bool)
    is_tr = ~is_val
    n_tr = int(is_tr.sum().item())
    n_va = int(is_val.sum().item())
    if n_tr < 8 or n_va < 4:
        return None, {"status": "split_too_small", "n_tr": n_tr, "n_va": n_va}

    g_tr = g_all[is_tr].to(device)
    ll_tr = ens_lp_tgt[is_tr].to(device)
    hit_tr = rc_hit_all[is_tr].float().to(device)

    g_va = g_all[is_val].to(device)
    ll_va = ens_lp_tgt[is_val].to(device)
    hit_va = rc_hit_all[is_val].float().to(device)

    torch.manual_seed(4045)
    net = RC.Bonus().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.007, weight_decay=0.01)

    def _cost(feats, ll, hit):
        b = net(feats)
        return torch.log1p(torch.exp(b).sum(dim=1)) - torch.log1p(
            (torch.exp((b - ll[:, None]).clamp(max=50.0)) * hit).sum(dim=1)
        )

    n_steps = 80 if smoke_mode else 400
    bs = min(512, n_tr)
    with torch.enable_grad():
        for _ in range(n_steps):
            ind = torch.randint(n_tr, (bs,), device=device)
            loss = _cost(g_tr[ind], ll_tr[ind], hit_tr[ind]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()

    net.eval()
    with torch.no_grad():
        val_delta_nats = 0.0
        for i in range(0, n_va, 1024):
            val_delta_nats += float(_cost(g_va[i : i + 1024], ll_va[i : i + 1024], hit_va[i : i + 1024]).double().sum().item())

    val_bytes = sum(float(doc_bytes.get(d, 0.0)) for d in val_docs)
    val_gain_bpb = -val_delta_nats / (max(1.0, val_bytes) * math.log(2.0))
    enabled = bool(val_gain_bpb > 0.0002 or smoke_mode)
    rb_info = {
        "status": "enabled" if enabled else "rejected",
        "fit_positions": n_tr,
        "val_positions": n_va,
        "val_docs": len(val_docs),
        "val_bytes": int(round(val_bytes)),
        "val_gain_bpb": round(val_gain_bpb, 6),
    }
    if not enabled:
        return None, rb_info
    rb_sd = {k: v.detach().cpu().tolist() for k, v in net.state_dict().items()}
    return rb_sd, rb_info


def calibrate_and_write_ensemble(
    out_dir: str,
    member_rel_dirs: list,
    ctok: M.CopyTikTok,
    holdout_texts: list,
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    smoke_mode: bool = False,
):
    """In-clock 8-GPU calibration of ensemble weights, temps & rendercopy bonus, writing `ensemble.json`."""
    t0 = time.perf_counter()
    K = len(member_rel_dirs)
    assert K >= 2, "Need at least 2 members for ensemble calibration"

    n_docs = len(holdout_texts)
    all_windows = []
    doc_bytes_r0 = {}
    tot_bytes_loc = 0.0
    for d_idx in range(n_docs):
        text = holdout_texts[d_idx]
        if not text:
            continue
        if smoke_mode and len(text) > max(seq_len * 16, 24000):
            text = text[:max(seq_len * 16, 24000)]
        ids_list = ctok.encode(text)
        if len(ids_list) < 32:
            continue
        offs_list = ctok.token_offsets(text)
        asst_sp = assistant_spans(text)
        tc_sp = tool_call_spans(text, asst_sp)
        a_spans = tool_args_spans(text, tc_sp)
        a_bytes = span_bytes(text, a_spans)
        if a_bytes <= 0 or not offs_list:
            continue
        offs_np = np.asarray(offs_list, dtype=np.int64)
        a_mask = model_output_mask(text, offs_np, a_spans)
        if rank == 0:
            tot_bytes_loc += float(a_bytes)
            doc_bytes_r0[int(d_idx)] = float(a_bytes)
        S = max(1, seq_len // 2)
        lo, prev = 0, 0
        n_tok = len(ids_list)
        while lo < n_tok:
            hi = min(lo + seq_len, n_tok)
            sf = max(1, prev - lo)
            win_ids_list = ids_list[lo:hi]
            win_mask_np = a_mask[lo:hi]
            if len(win_ids_list) > sf and bool(win_mask_np[sf:].any()):
                all_windows.append((len(win_ids_list), int(d_idx), sf, win_ids_list, win_mask_np[sf:len(win_ids_list)]))
            if hi == n_tok:
                break
            prev = hi
            lo += S

    # Strictly window-level length-balanced sharding across all 8 GPUs
    all_windows.sort(key=lambda w: -w[0])
    my_windows = []
    for (_, d_idx, sf, win_ids_list, sel_np) in all_windows[rank::world]:
        ids_1d = torch.tensor(win_ids_list, dtype=torch.long, device=device)
        sel_pos = torch.nonzero(
            torch.from_numpy(sel_np).to(device=device, dtype=torch.bool),
            as_tuple=False,
        ).squeeze(-1)
        pred_idx_np = sel_pos.detach().cpu().numpy() + (sf - 1)
        p_rc, c_rc, f_rc = RC.candidates(win_ids_list, ctok)
        if len(p_rc) > 0:
            keep = np.isin(p_rc, pred_idx_np)
            p_rc, c_rc, f_rc = p_rc[keep], c_rc[keep], f_rc[keep]
        my_windows.append((d_idx, sf, ids_1d, sel_pos, p_rc, c_rc, f_rc))

    nT = len(TEMPS)
    loc_member_lps = []
    loc_rc_cands = []
    loc_rc_tgt = []
    loc_rc_max = []

    loc_rc_feats_list, loc_rc_hit_list, loc_rc_doc_list = [], [], []
    for (d_idx, sf, ids_1d, sel_pos, p_rc, c_rc, f_rc) in my_windows:
        if len(p_rc) > 0:
            tgt_np = np.asarray(ids_1d.detach().cpu().numpy(), dtype=np.int64)[p_rc + 1]
            hit_np = (c_rc == tgt_np[:, None]) & (f_rc[:, :, 0] != 0.0)
            loc_rc_feats_list.append(torch.from_numpy(f_rc.astype(np.float32)))
            loc_rc_hit_list.append(torch.from_numpy(hit_np))
            loc_rc_doc_list.append(torch.full((len(p_rc),), int(d_idx), dtype=torch.int32))
    loc_rc_feats = torch.cat(loc_rc_feats_list, dim=0) if loc_rc_feats_list else torch.empty((0, RC.K, RC.NF), dtype=torch.float32)
    loc_rc_hit = torch.cat(loc_rc_hit_list, dim=0) if loc_rc_hit_list else torch.empty((0, RC.K), dtype=torch.bool)
    loc_rc_doc = torch.cat(loc_rc_doc_list, dim=0) if loc_rc_doc_list else torch.empty((0,), dtype=torch.int32)

    for k in range(K):
        mdir = os.path.join(out_dir, member_rel_dirs[k])
        mk = M._load_single(mdir, ctok, device)
        chunks = []
        rc_c_chunks, rc_t_chunks, rc_m_chunks = [], [], []
        for (d_idx, sf, ids_1d, sel_pos, p_rc, c_rc, f_rc) in my_windows:
            lg = mk.logits(ids_1d[None])[0]  # [T_w, V]
            pred_idx = sel_pos + (sf - 1)
            tgt = ids_1d.index_select(0, pred_idx + 1)
            lg_sel = lg.index_select(0, pred_idx).float()
            row_t = torch.empty((tgt.numel(), nT), dtype=torch.float32, device=device)
            for ti, Tval in enumerate(TEMPS):
                lp = F.log_softmax(lg_sel * (1.0 / Tval), dim=-1)
                row_t[:, ti] = lp.gather(1, tgt.unsqueeze(-1)).squeeze(-1)
            chunks.append(row_t.cpu())

            if len(p_rc) > 0:
                p_t = torch.as_tensor(p_rc, dtype=torch.long, device=device)
                c_t = torch.as_tensor(c_rc, dtype=torch.long, device=device)
                tgt_rc = ids_1d.index_select(0, p_t + 1)
                lg_rc = lg.index_select(0, p_t).float()
                c_out = torch.empty((len(p_rc), RC.K, nT), dtype=torch.float16, device=device)
                t_out = torch.empty((len(p_rc), nT), dtype=torch.float32, device=device)
                m_out = torch.empty((len(p_rc), nT), dtype=torch.float16, device=device)
                for ti, Tval in enumerate(TEMPS):
                    lp = F.log_softmax(lg_rc * (1.0 / Tval), dim=-1)
                    c_out[:, :, ti] = lp.gather(1, c_t).to(torch.float16)
                    t_out[:, ti] = lp.gather(1, tgt_rc.unsqueeze(-1)).squeeze(-1)
                    m_out[:, ti] = lp.amax(dim=-1).to(torch.float16)
                rc_c_chunks.append(c_out.cpu())
                rc_t_chunks.append(t_out.cpu())
                rc_m_chunks.append(m_out.cpu())
                del lg_rc, c_out, t_out, m_out

            del lg, lg_sel, row_t

        loc_member_lps.append(torch.cat(chunks, dim=0) if chunks else torch.empty((0, nT), dtype=torch.float32))
        loc_rc_cands.append(torch.cat(rc_c_chunks, dim=0) if rc_c_chunks else torch.empty((0, RC.K, nT), dtype=torch.float16))
        loc_rc_tgt.append(torch.cat(rc_t_chunks, dim=0) if rc_t_chunks else torch.empty((0, nT), dtype=torch.float32))
        loc_rc_max.append(torch.cat(rc_m_chunks, dim=0) if rc_m_chunks else torch.empty((0, nT), dtype=torch.float16))
        del mk
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    loc_pkg = (
        loc_member_lps, float(tot_bytes_loc), doc_bytes_r0,
        loc_rc_feats, loc_rc_hit, loc_rc_doc,
        loc_rc_cands, loc_rc_tgt, loc_rc_max,
    )
    if use_ddp:
        gathered = [None for _ in range(world)] if rank == 0 else None
        dist.gather_object(loc_pkg, gathered, dst=0)
    else:
        gathered = [loc_pkg]

    weights = [1.0 / K] * K
    temps = [1.0] * K
    ens_info = {"status": "uniform_fallback"}

    if rank == 0:
        total_bytes = sum(x[1] for x in gathered)
        doc_bytes = {}
        for g in gathered:
            doc_bytes.update(g[2])
        per_k = [
            torch.cat([g[0][k] for g in gathered if g[0][k].numel() > 0], dim=0)
            if any(g[0][k].numel() > 0 for g in gathered)
            else torch.empty((0, nT), dtype=torch.float32)
            for k in range(K)
        ]
        n_toks_eval = int(per_k[0].shape[0]) if per_k else 0
        render_bonus_sd = None
        rb_info = {"status": "skipped"}

        if total_bytes > 0.0 and n_toks_eval > 0:
            logp_all = torch.stack(per_k, dim=0)  # [K, N, nT]
            t1_idx = TEMPS.index(1.00)
            single_bpbs = [
                round(_eval_mixture_bpb(logp_all, [1.0 if j == k else 0.0 for j in range(K)], [t1_idx] * K, total_bytes), 6)
                for k in range(K)
            ]
            best_t_idx = []
            single_best_t_bpbs = []
            for k in range(K):
                b_ti, b_val = t1_idx, 1e9
                for ti in range(nT):
                    v = _eval_mixture_bpb(logp_all, [1.0 if j == k else 0.0 for j in range(K)], [ti] * K, total_bytes)
                    if v < b_val:
                        b_val, b_ti = v, ti
                best_t_idx.append(b_ti)
                single_best_t_bpbs.append(round(b_val, 6))

            best_w = [1.0 / K] * K
            best_ti = list(best_t_idx)
            best_bpb = _eval_mixture_bpb(logp_all, best_w, best_ti, total_bytes)

            if K == 2:
                w_grid = [0.0, 0.10, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.90, 1.0]
                for w0 in w_grid:
                    w_cand = [w0, 1.0 - w0]
                    for t0i in range(nT):
                        for t1i in range(nT):
                            v = _eval_mixture_bpb(logp_all, w_cand, [t0i, t1i], total_bytes)
                            if v < best_bpb:
                                best_bpb = v
                                best_w = w_cand
                                best_ti = [t0i, t1i]
            else:
                cand_ws = [[1.0 / K] * K]
                for k in range(K):
                    w_s = [0.0] * K
                    w_s[k] = 1.0
                    cand_ws.append(w_s)
                if K == 3:
                    for a in range(0, 11):
                        for b in range(0, 11 - a):
                            c = 10 - a - b
                            cand_ws.append([a / 10.0, b / 10.0, c / 10.0])
                for w_cand in cand_ws:
                    v = _eval_mixture_bpb(logp_all, w_cand, best_ti, total_bytes)
                    if v < best_bpb:
                        best_bpb = v
                        best_w = list(w_cand)
                for _ in range(2):
                    for k in range(K):
                        for ti in range(nT):
                            t_try = list(best_ti)
                            t_try[k] = ti
                            v = _eval_mixture_bpb(logp_all, best_w, t_try, total_bytes)
                            if v < best_bpb:
                                best_bpb = v
                                best_ti = t_try

            weights = [round(float(x), 4) for x in best_w]
            temps = [float(TEMPS[i]) for i in best_ti]

            # Fit & strictly doc-level validate rendercopy.Bonus on exact ensemble log-probs (zero extra forwards)
            rc_feats_all = torch.cat([g[3] for g in gathered if g[3].numel() > 0], dim=0) if any(g[3].numel() > 0 for g in gathered) else torch.empty((0, RC.K, RC.NF))
            rc_hit_all = torch.cat([g[4] for g in gathered if g[4].numel() > 0], dim=0) if any(g[4].numel() > 0 for g in gathered) else torch.empty((0, RC.K), dtype=torch.bool)
            rc_doc_all = torch.cat([g[5] for g in gathered if g[5].numel() > 0], dim=0) if any(g[5].numel() > 0 for g in gathered) else torch.empty((0,), dtype=torch.int32)
            rc_c_all = [
                torch.cat([g[6][k] for g in gathered if g[6][k].numel() > 0], dim=0)
                if any(g[6][k].numel() > 0 for g in gathered)
                else torch.empty((0, RC.K, nT), dtype=torch.float16)
                for k in range(K)
            ]
            rc_t_all = [
                torch.cat([g[7][k] for g in gathered if g[7][k].numel() > 0], dim=0)
                if any(g[7][k].numel() > 0 for g in gathered)
                else torch.empty((0, nT), dtype=torch.float32)
                for k in range(K)
            ]
            rc_m_all = [
                torch.cat([g[8][k] for g in gathered if g[8][k].numel() > 0], dim=0)
                if any(g[8][k].numel() > 0 for g in gathered)
                else torch.empty((0, nT), dtype=torch.float16)
                for k in range(K)
            ]
            render_bonus_sd, rb_info = _fit_render_bonus_on_ensemble(
                rc_feats_all, rc_hit_all, rc_doc_all,
                rc_c_all, rc_t_all, rc_m_all,
                weights, best_ti, doc_bytes, device, smoke_mode=smoke_mode,
            )

            best_single = min(single_bpbs)
            ens_info = {
                "status": "calibrated",
                "n_tokens": n_toks_eval,
                "total_arg_bytes": int(round(total_bytes)),
                "single_bpbs_t1": single_bpbs,
                "single_bpbs_best_t": single_best_t_bpbs,
                "ensemble_bpb": round(best_bpb, 6),
                "gain_vs_best_single": round(best_single - best_bpb, 6),
                "weights": weights,
                "temps": temps,
                "render_bonus": rb_info,
                "cal_s": round(time.perf_counter() - t0, 2),
            }

        ecfg = {
            "members": list(member_rel_dirs),
            "weights": weights,
            "temps": temps,
            "seq_len": int(seq_len),
            "calibration": ens_info,
        }
        if render_bonus_sd is not None:
            ecfg["render_bonus"] = render_bonus_sd
        with open(os.path.join(out_dir, "ensemble.json"), "w", encoding="utf-8") as f:
            json.dump(ecfg, f, indent=2)

        cau_d, st_d = _verify_saved_ensemble(out_dir, device, seq_len)
        if (cau_d > 5e-4 or st_d > 1e-4) and "render_bonus" in ecfg:
            del ecfg["render_bonus"]
            rb_info["status"] = "rejected_verify"
            with open(os.path.join(out_dir, "ensemble.json"), "w", encoding="utf-8") as f:
                json.dump(ecfg, f, indent=2)
            cau_d, st_d = _verify_saved_ensemble(out_dir, device, seq_len)

        ens_info["causal_max_diff"] = float(cau_d)
        ens_info["stateless_max_diff"] = float(st_d)
        ecfg["calibration"] = ens_info
        with open(os.path.join(out_dir, "ensemble.json"), "w", encoding="utf-8") as f:
            json.dump(ecfg, f, indent=2)
        print(
            f"[ensemble cal] members={member_rel_dirs} weights={weights} temps={temps} "
            f"single={ens_info.get('single_bpbs_t1')} ens={ens_info.get('ensemble_bpb')} "
            f"gain={ens_info.get('gain_vs_best_single', 0.0):+.6f} rb={rb_info} "
            f"cau={cau_d:.2e} st={st_d:.2e} ({ens_info.get('cal_s', 0.0):.1f}s)",
            flush=True,
        )

    if use_ddp:
        bcast = [weights, temps, ens_info]
        dist.broadcast_object_list(bcast, src=0)
        weights, temps, ens_info = bcast
    return weights, temps, ens_info
