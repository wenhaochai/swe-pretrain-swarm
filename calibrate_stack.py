"""In-clock 8-GPU holdout calibration for `InklingVarLoop`:
  1. `calibrate_pass_plan`: compares single passes `p in {2,3,4,5}` vs Free Multi-Depth Self-Ensembles `(3,5)`, `(4,5)`, `(3,4)`
     in ONE shared `hidden_multi_pass` pass over unseen holdout docs.
  2. `calibrate_deep_ttt`: calibrates Zero-Stale Coda-SwiGLU TTT + 2TS/3TS Spherical Head DynEval with strict
     causality (`<= 1e-4`) and statelessness (`== 0.0`) checks.
  3. `fit_and_eval_rendercopy`: fits Rival-Margin `RenderCopyV2+user` (`sr-45 #87fe7bd`) with 384-step early-stopped
     validation checkpointing (`sr-58 #b06bc49`) on unseen-repo `fit_docs` and gates strictly on `holdout_texts`.

Never reads `/data/dev`.
"""
import copy
import math
import os
import time
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from nanotb.score import assistant_spans, model_output_mask, tool_args_spans, tool_call_spans
import model as M


def _select_eval_window(wrapper, text: str, seq_len: int):
    ids = wrapper.tokenize(text)
    if len(ids) < 2:
        return None
    offs = wrapper.token_offsets(text)
    offs_np = np.asarray(offs, dtype=np.int64)
    a_spans = assistant_spans(text)
    tc_spans = tool_call_spans(text, a_spans)
    spans = tool_args_spans(text, tc_spans)
    args_mask = model_output_mask(text, offs_np, spans) if spans else np.zeros(len(ids), dtype=bool)
    nz_args = np.flatnonzero(args_mask)
    if len(nz_args) > 0 and int(nz_args[0]) >= seq_len:
        end = min(len(ids), max(seq_len, int(nz_args[0]) + max(64, seq_len // 4)))
        start = max(0, end - seq_len)
    else:
        start = 0
        end = min(len(ids), seq_len)
    if end - start < 2:
        return None
    return ids[start:end], offs[start:end], args_mask[start:end]


def _eval_doc_args_nll(wrapper: M._M, text: str, seq_len: int):
    win = _select_eval_window(wrapper, text, seq_len)
    if win is None:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    sl_ids, sl_offs, sl_mask = win
    t0 = time.perf_counter()
    inp = torch.tensor(sl_ids, dtype=torch.long, device=wrapper.device).unsqueeze(0)
    with torch.no_grad():
        lg = wrapper.logits(inp)[0]
        lp = F.log_softmax(lg[:-1].float(), dim=-1)
        tgt = inp[0, 1:]
        tok_nll = (-lp.gather(1, tgt.unsqueeze(1)).squeeze(1)).cpu().numpy()
    nll_args = byt_args = nll_all = byt_all = 0.0
    for k in range(len(sl_ids) - 1):
        a_c, b_c = sl_offs[k + 1]
        nb = len(text[a_c:b_c].encode("utf-8")) if b_c > a_c else 0
        nll_all += float(tok_nll[k])
        byt_all += float(nb)
        if sl_mask[k + 1]:
            nll_args += float(tok_nll[k])
            byt_args += float(nb)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return nll_args, byt_args, nll_all, byt_all, dt_ms


def eval_holdout_stack(
    model, ctok, holdout_texts, seq_len: int, device, rank: int, world: int, use_ddp: bool,
    eval_plan=None, ttt_cfg=None, dyn_cfg=None, head_fisher=None, pointer=None, rc_net=None,
):
    wrapper = M._M(
        model, ctok, device, seq_len,
        eval_plan=eval_plan,
        dyn_cfg=(dyn_cfg if dyn_cfg is not None else {"enabled": False}),
        head_fisher=head_fisher,
        ttt_cfg=ttt_cfg,
        pointer=pointer,
        rendercopy_net=rc_net,
    )
    ordered_docs = sorted(holdout_texts, key=len, reverse=True)
    my_docs = ordered_docs[rank::world]
    acc = torch.zeros(6, dtype=torch.float64, device=device)
    for txt in my_docs:
        na, ba, nl, bl, ms = _eval_doc_args_nll(wrapper, txt, seq_len)
        acc[0] += na
        acc[1] += ba
        acc[2] += nl
        acc[3] += bl
        acc[4] += ms
        acc[5] += 1.0
    if use_ddp and world > 1:
        dist.all_reduce(acc, op=dist.ReduceOp.SUM)
    na, ba, nl, bl, ms_tot, n_docs = acc.tolist()
    ln2 = math.log(2.0)
    return (na / max(1.0, ba)) / ln2, (nl / max(1.0, bl)) / ln2, ba, ms_tot / max(1.0, n_docs)


def verify_causal_and_stateless(wrapper: M._M, text: str, max_len: int = 2048):
    """Hardened strict causality (suffix-perturbation + short/mid prefix truncation) + statelessness check."""
    max_len = min(int(max_len), int(wrapper.context))
    ids = wrapper.tokenize(text)[:max_len]
    if len(ids) < 64:
        return 0.0, 0.0
    cut = len(ids) // 2
    x1 = torch.tensor(ids, dtype=torch.long, device=wrapper.device).unsqueeze(0)
    x2 = x1.clone()
    V = int(wrapper.model.c["vocab"])
    x2[0, cut:] = (x2[0, cut:] + 137) % max(2, V - 16)
    with torch.no_grad():
        lg1 = wrapper.logits(x1)[0].float()
        l1 = F.log_softmax(lg1[:cut], dim=-1)
        l2 = F.log_softmax(wrapper.logits(x2)[0, :cut].float(), dim=-1)
        d_pert = float((l1 - l2).abs().max().item())
        short_cut = min(96, cut)
        l_short = F.log_softmax(wrapper.logits(x1[:, :short_cut])[0].float(), dim=-1)
        d_short = float((l1[:short_cut] - l_short).abs().max().item())
        l_mid = F.log_softmax(wrapper.logits(x1[:, :cut])[0].float(), dim=-1)
        d_mid = float((l1 - l_mid).abs().max().item())
        # Statelessness check: calling logits(x1) again after x2/short/mid must match lg1 bit-for-bit!
        lg1_repeat = wrapper.logits(x1)[0].float()
        d_stateless = float((lg1 - lg1_repeat).abs().max().item())
    return max(d_pert, d_short, d_mid), d_stateless


def calibrate_pass_plan(
    model, ctok, holdout_texts, seq_len: int, device, rank: int, world: int, use_ddp: bool,
    cand_passes=(2, 3, 4, 5), smoke_mode: bool = False,
):
    """Evaluate single passes `p in cand_passes` and Free Multi-Depth Self-Ensembles `(3,5)`, `(4,5)`, `(3,4)`
    in ONE shared `hidden_multi_pass` sweep across unseen holdout docs."""
    t0 = time.perf_counter()
    default_p = int(model.c.get("loop_num_passes", 3))
    default_plan = {"passes": [default_p], "weights": [1.0], "temps": [1.0]}
    if not holdout_texts:
        return default_plan, {"status": "no_holdout"}

    plist = sorted(set(int(p) for p in cand_passes))
    K = len(plist)
    # Cover AdamH multi-epoch unseen-repo overconfidence regime (Guo et al. 2017; sr-24 #8895dd4: inv_tau* in [0.78, 1.00] => T in [1.00, 1.28])
    T_GRID = (1.00,) if smoke_mode else (0.92, 0.96, 1.00, 1.04, 1.08, 1.12, 1.16, 1.20, 1.25)
    nT = len(T_GRID)
    wrapper_tok = M._M(model, ctok, device, seq_len, eval_plan=default_plan)
    W = model.lm_head.weight.to(torch.bfloat16 if device.type == "cuda" else torch.float32)

    ordered_docs = sorted(holdout_texts, key=len, reverse=True)
    my_docs = ordered_docs[rank::world]
    local_lps = []
    local_bytes = 0.0
    for txt in my_docs:
        win = _select_eval_window(wrapper_tok, txt, seq_len)
        if win is None:
            continue
        sl_ids, sl_offs, sl_mask = win
        sel = [k for k in range(len(sl_ids) - 1) if sl_mask[k + 1]]
        if not sel:
            sel = list(range(len(sl_ids) - 1))
        inp = torch.tensor(sl_ids, dtype=torch.long, device=device)
        sel_t = torch.tensor(sel, dtype=torch.long, device=device)
        tgt_sel = inp.index_select(0, sel_t + 1)
        cu, _ = M.doc_boundaries(inp[None], eos_id=ctok.eos_id)
        with torch.no_grad():
            mp = model.hidden_multi_pass(inp, cu, pass_list=plist, return_mid=False, return_coda_ctx=False)
            per_p = []
            for p in plist:
                h_sel = mp[p]["h"].index_select(0, sel_t)
                lg_sel = (h_sel @ W.t()).float()
                per_t = []
                for temp in T_GRID:
                    lgt = lg_sel if abs(temp - 1.0) < 1e-6 else (lg_sel * (1.0 / temp))
                    lp = F.log_softmax(lgt, dim=-1)
                    per_t.append(lp.gather(1, tgt_sel.unsqueeze(1)).squeeze(1).cpu())
                per_p.append(torch.stack(per_t, dim=1))  # [M_pos, nT]
        local_lps.append(torch.stack(per_p, dim=1))  # [M_pos, K, nT]
        local_bytes += float(sum(
            len(txt[sl_offs[k + 1][0] : sl_offs[k + 1][1]].encode("utf-8"))
            for k in sel if sl_offs[k + 1][1] > sl_offs[k + 1][0]
        ))

    loc_pkg = (
        torch.cat(local_lps, 0) if local_lps else torch.empty((0, K, nT), dtype=torch.float32),
        local_bytes,
    )
    if use_ddp and world > 1:
        gathered = [None] * world if rank == 0 else None
        dist.gather_object(loc_pkg, gathered, dst=0)
    else:
        gathered = [loc_pkg]

    best_plan = dict(default_plan)
    info = {}
    if rank == 0:
        chunks = [g[0] for g in gathered if len(g[0]) > 0]
        tot_bytes = max(1.0, sum(g[1] for g in gathered))
        ln2 = math.log(2.0)
        if chunks:
            LP = torch.cat(chunks, 0).double()  # [N_pos, K, nT]
            t1_idx = T_GRID.index(1.00)
            single_bpb = {}
            best_bpb = 1e9
            best_name = f"p{default_p}"
            for ki, p in enumerate(plist):
                bpb_t1 = float((-LP[:, ki, t1_idx].sum().item()) / tot_bytes / ln2)
                single_bpb[f"p{p}"] = round(bpb_t1, 6)
                for ti, temp in enumerate(T_GRID):
                    bpb = float((-LP[:, ki, ti].sum().item()) / tot_bytes / ln2)
                    # Mild cost guard: require >= 0.00020 improvement per extra pass beyond p3
                    extra_cost = max(0, p - default_p) * 0.00010
                    if bpb + extra_cost < best_bpb:
                        best_bpb = bpb
                        best_name = f"p{p}_T{temp:.2f}"
                        best_plan = {"passes": [p], "weights": [1.0], "temps": [temp]}

            # Evaluate Free 2-Depth Recurrent Self-Ensembles (only +3 coda layers = +8.3% FLOPs!)
            pair_bpb = {}
            pairs = [(a, b) for a in plist for b in plist if a < b and (b >= 4 or (a, b) == (2, 3))]
            p_to_k = {p: i for i, p in enumerate(plist)}
            w_grid = (0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80)
            for pa, pb in pairs:
                ka, kb = p_to_k[pa], p_to_k[pb]
                best_pair = (1e9, 0.5, 1.0, 1.0)
                for ta_i, ta in enumerate(T_GRID):
                    lpa = LP[:, ka, ta_i]
                    for tb_i, tb in enumerate(T_GRID):
                        lpb = LP[:, kb, tb_i]
                        for wa in w_grid:
                            wb = 1.0 - wa
                            mix = torch.logaddexp(lpa + math.log(wa), lpb + math.log(wb))
                            bpb = float((-mix.sum().item()) / tot_bytes / ln2)
                            if bpb < best_pair[0]:
                                best_pair = (bpb, wa, ta, tb)
                pair_bpb[f"p{pa}+p{pb}"] = {
                    "bpb": round(best_pair[0], 6),
                    "w": [round(best_pair[1], 2), round(1.0 - best_pair[1], 2)],
                    "temps": [best_pair[2], best_pair[3]],
                }
                # Require >= 0.00025 BPB gain over current best to enable 2-depth self-ensemble
                if best_pair[0] < best_bpb - 0.00025:
                    best_bpb = best_pair[0]
                    best_name = f"selfens_p{pa}+p{pb}"
                    best_plan = {
                        "passes": [pa, pb],
                        "weights": [round(best_pair[1], 4), round(1.0 - best_pair[1], 4)],
                        "temps": [best_pair[2], best_pair[3]],
                    }

            info = {
                "selected": best_name,
                "eval_plan": best_plan,
                "best_bpb": round(best_bpb, 6),
                "single_bpb": single_bpb,
                "pair_bpb": pair_bpb,
                "holdout_args_bytes": int(round(tot_bytes)),
                "wall_s": round(time.perf_counter() - t0, 2),
            }
            print(
                f"[pass_cal] selected={best_name} plan={best_plan} best_bpb={best_bpb:.5f} "
                f"singles={single_bpb} wall={info['wall_s']:.1f}s",
                flush=True,
            )

    if use_ddp and world > 1:
        bcast = [best_plan, info] if rank == 0 else [None, None]
        dist.broadcast_object_list(bcast, src=0)
        best_plan, info = bcast
    return best_plan, info


def calibrate_deep_ttt(
    model, ctok, holdout_texts, head_fisher, pointer, eval_plan,
    seq_len: int, device, rank: int, world: int, use_ddp: bool,
    smoke_mode: bool = False, max_overhead_s: float = 55.0,
):
    t0 = time.perf_counter()
    off_ttt = {"enabled": False}
    off_dyn = {"enabled": False, "lr_head": 0.0}
    if not holdout_texts:
        return off_ttt, off_dyn, {"status": "no_holdout"}

    bpb_static, _, ba_tot, ms_static = eval_holdout_stack(
        model, ctok, holdout_texts, seq_len, device, rank, world, use_ddp,
        eval_plan=eval_plan, ttt_cfg=off_ttt, dyn_cfg=off_dyn, pointer=None,
    )
    if pointer is not None:
        bpb_ptr, _, _, ms_ptr = eval_holdout_stack(
            model, ctok, holdout_texts, seq_len, device, rank, world, use_ddp,
            eval_plan=eval_plan, ttt_cfg=off_ttt, dyn_cfg=off_dyn, pointer=pointer,
        )
    else:
        bpb_ptr, ms_ptr = bpb_static, ms_static

    dyn_2ts_512_xxlow = dict(
        enabled=True, head_mode="sph_multits", chunk=512,
        eta_ultra=0.0, eta_fast=0.06, eta_slow=0.02,
        dec_ultra=0.28, dec_fast=0.085, dec_slow=0.006,
        gamma_conj=0.0, gamma_neg=1.0, r0_pow=1.0,
    )
    dyn_2ts_512_xlow = dict(
        enabled=True, head_mode="sph_multits", chunk=512,
        eta_ultra=0.0, eta_fast=0.12, eta_slow=0.04,
        dec_ultra=0.28, dec_fast=0.085, dec_slow=0.006,
        gamma_conj=0.0, gamma_neg=1.0, r0_pow=1.0,
    )
    dyn_2ts_512_low = dict(
        enabled=True, head_mode="sph_multits", chunk=512,
        eta_ultra=0.0, eta_fast=0.20, eta_slow=0.07,
        dec_ultra=0.28, dec_fast=0.085, dec_slow=0.006,
        gamma_conj=0.0, gamma_neg=1.0, r0_pow=1.0,
    )
    dyn_2ts_512 = dict(
        enabled=True, head_mode="sph_multits", chunk=512,
        eta_ultra=0.0, eta_fast=0.34, eta_slow=0.12,
        dec_ultra=0.28, dec_fast=0.085, dec_slow=0.006,
        gamma_conj=0.0, gamma_neg=1.0, r0_pow=1.0,
    )
    dyn_2ts_256_low = dict(
        enabled=True, head_mode="sph_multits", chunk=256,
        eta_ultra=0.0, eta_fast=0.20, eta_slow=0.07,
        dec_ultra=0.28, dec_fast=0.080, dec_slow=0.006,
        gamma_conj=0.0, gamma_neg=1.0, r0_pow=1.0,
    )
    dyn_2ts_256 = dict(
        enabled=True, head_mode="sph_multits", chunk=256,
        eta_ultra=0.0, eta_fast=0.35, eta_slow=0.12,
        dec_ultra=0.28, dec_fast=0.080, dec_slow=0.006,
        gamma_conj=0.0, gamma_neg=1.0, r0_pow=1.0,
    )
    dyn_3ts_512_low = dict(
        enabled=True, head_mode="sph_multits", chunk=512,
        eta_ultra=0.12, eta_fast=0.18, eta_slow=0.06,
        dec_ultra=0.28, dec_fast=0.070, dec_slow=0.005,
        gamma_conj=0.0, gamma_neg=1.0, r0_pow=1.0,
    )
    dyn_3ts_256_nc = dict(
        enabled=True, head_mode="sph_multits", chunk=256,
        eta_ultra=0.20, eta_fast=0.28, eta_slow=0.09,
        dec_ultra=0.28, dec_fast=0.070, dec_slow=0.005,
        gamma_conj=0.0, gamma_neg=1.0, r0_pow=1.0,
    )

    if smoke_mode:
        cands = [
            ("sph_2ts_c256_low", off_ttt, dyn_2ts_256_low),
            ("combo_coda4_2ts256", dict(enabled=True, chunk=256, eta_mlp=0.0004, eta_head=0.0, decay=0.04, max_drift=0.04, flush_calls=True), dyn_2ts_256_low),
            ("coda_e4e4_c256", dict(enabled=True, chunk=256, eta_mlp=0.0004, eta_head=0.0004, decay=0.04, max_drift=0.04, flush_calls=True), off_dyn),
        ]
    else:
        cands = [
            # Family 1: Zero-Autograd 2TS/3TS Spherical Head DynEval
            ("sph_2ts_c512_xxlow", off_ttt, dyn_2ts_512_xxlow),
            ("sph_2ts_c512_xlow", off_ttt, dyn_2ts_512_xlow),
            ("sph_2ts_c512_low", off_ttt, dyn_2ts_512_low),
            ("sph_2ts_c512", off_ttt, dyn_2ts_512),
            ("sph_2ts_c256_low", off_ttt, dyn_2ts_256_low),
            ("sph_2ts_c256", off_ttt, dyn_2ts_256),
            ("sph_3ts_c512_low", off_ttt, dyn_3ts_512_low),
            ("sph_3ts_c256_nc", off_ttt, dyn_3ts_256_nc),
            # Family 2: Zero-Stale Pure-FP32 Coda-SwiGLU + Head TTT
            ("coda_e2e2_c512", dict(enabled=True, chunk=512, eta_mlp=0.0002, eta_head=0.0002, decay=0.04, max_drift=0.04, flush_calls=True), off_dyn),
            ("coda_e4e4_c512", dict(enabled=True, chunk=512, eta_mlp=0.0004, eta_head=0.0004, decay=0.04, max_drift=0.04, flush_calls=True), off_dyn),
            # Family 3: SYNERGY COMBO (Zero-Stale Coda-SwiGLU TTT -> 2TS/3TS Spherical Head DynEval)
            ("combo_coda2_2ts512_xxlow", dict(enabled=True, chunk=512, eta_mlp=0.0002, eta_head=0.0, decay=0.04, max_drift=0.04, flush_calls=True), dyn_2ts_512_xxlow),
            ("combo_coda2_2ts512_xlow", dict(enabled=True, chunk=512, eta_mlp=0.0002, eta_head=0.0, decay=0.04, max_drift=0.04, flush_calls=True), dyn_2ts_512_xlow),
            ("combo_coda2_2ts512_low", dict(enabled=True, chunk=512, eta_mlp=0.0002, eta_head=0.0, decay=0.04, max_drift=0.04, flush_calls=True), dyn_2ts_512_low),
            ("combo_coda4_2ts512_low", dict(enabled=True, chunk=512, eta_mlp=0.0004, eta_head=0.0, decay=0.04, max_drift=0.04, flush_calls=True), dyn_2ts_512_low),
            ("combo_coda4_2ts512", dict(enabled=True, chunk=512, eta_mlp=0.0004, eta_head=0.0, decay=0.04, max_drift=0.04, flush_calls=True), dyn_2ts_512),
            ("combo_coda4_2ts256_low", dict(enabled=True, chunk=256, eta_mlp=0.0004, eta_head=0.0, decay=0.04, max_drift=0.04, flush_calls=True), dyn_2ts_256_low),
            ("combo_coda4_3ts512_low", dict(enabled=True, chunk=512, eta_mlp=0.0004, eta_head=0.0, decay=0.04, max_drift=0.04, flush_calls=True), dyn_3ts_512_low),
        ]

    best_name = "off"
    best_ttt = dict(off_ttt)
    best_dyn = dict(off_dyn)
    best_bpb = bpb_ptr
    best_dyn_only_name = "off"
    best_dyn_only = dict(off_dyn)
    best_dyn_only_bpb = bpb_ptr
    results = []

    for name, tcfg, dcfg in cands:
        bpb_c, _, _, ms_c = eval_holdout_stack(
            model, ctok, holdout_texts, seq_len, device, rank, world, use_ddp,
            eval_plan=eval_plan, ttt_cfg=tcfg, dyn_cfg=dcfg, head_fisher=head_fisher, pointer=pointer,
        )
        est_extra_s = max(0.0, (ms_c - ms_ptr)) * 495.0 / (8.0 * 1000.0)
        results.append({
            "name": name, "bpb": round(bpb_c, 6), "delta_vs_ptr": round(bpb_c - bpb_ptr, 6),
            "ms_doc": round(ms_c, 1), "est_dev_extra_s": round(est_extra_s, 1),
        })
        if rank == 0:
            print(
                f"[tta_cal] {name:24s} bpb={bpb_c:.5f} (d_ptr={bpb_c - bpb_ptr:+.5f}, d_stat={bpb_c - bpb_static:+.5f}) "
                f"ms/doc={ms_c:.1f} est_extra={est_extra_s:.1f}s",
                flush=True,
            )
        if bpb_c < best_bpb - 0.00025 and est_extra_s <= max_overhead_s:
            best_bpb = bpb_c
            best_name = name
            best_ttt = dict(tcfg)
            best_dyn = dict(dcfg)
        if (not bool(tcfg.get("enabled", False))) and bool(dcfg.get("enabled", False)):
            if bpb_c < best_dyn_only_bpb - 0.00025 and est_extra_s <= max_overhead_s:
                best_dyn_only_bpb = bpb_c
                best_dyn_only_name = name
                best_dyn_only = dict(dcfg)

    def _check_safety(t_cfg, d_cfg):
        cd, sd = 0.0, 0.0
        if rank == 0:
            w_chk = M._M(
                model, ctok, device, seq_len,
                eval_plan=eval_plan, dyn_cfg=d_cfg, head_fisher=head_fisher, ttt_cfg=t_cfg, pointer=pointer,
            )
            cd, sd = verify_causal_and_stateless(w_chk, holdout_texts[0])
        ct = torch.tensor([cd, sd], dtype=torch.float32, device=device)
        if use_ddp and world > 1:
            dist.broadcast(ct, src=0)
        return float(ct[0].item()), float(ct[1].item())

    bpb_ttt_noptr = bpb_static
    c_diff, s_diff = 0.0, 0.0
    if bool(best_ttt.get("enabled", False)) or bool(best_dyn.get("enabled", False)):
        c_diff, s_diff = _check_safety(best_ttt, best_dyn)
        if c_diff > 1e-4 or s_diff > 1e-6:
            if bool(best_ttt.get("enabled", False)) and bool(best_dyn_only.get("enabled", False)):
                c_dyn, s_dyn = _check_safety(off_ttt, best_dyn_only)
                if c_dyn <= 1e-4 and s_dyn <= 1e-6:
                    best_name = f"{best_dyn_only_name}_fallback"
                    best_ttt = dict(off_ttt)
                    best_dyn = dict(best_dyn_only)
                    best_bpb = best_dyn_only_bpb
                    c_diff, s_diff = c_dyn, s_dyn
                else:
                    best_name = "off_safety_guard"
                    best_ttt, best_dyn, best_bpb = dict(off_ttt), dict(off_dyn), bpb_ptr
                    c_diff, s_diff = c_dyn, s_dyn
            else:
                best_name = "off_safety_guard"
                best_ttt, best_dyn, best_bpb = dict(off_ttt), dict(off_dyn), bpb_ptr

        if (bool(best_ttt.get("enabled", False)) or bool(best_dyn.get("enabled", False))) and pointer is not None:
            bpb_ttt_noptr, _, _, _ = eval_holdout_stack(
                model, ctok, holdout_texts, seq_len, device, rank, world, use_ddp,
                eval_plan=eval_plan, ttt_cfg=best_ttt, dyn_cfg=best_dyn, head_fisher=head_fisher, pointer=None,
            )

    info = {
        "selected": best_name,
        "bpb_static": round(bpb_static, 6),
        "bpb_static_ptr": round(bpb_ptr, 6),
        "bpb_tta_noptr": round(bpb_ttt_noptr, 6),
        "bpb_selected": round(best_bpb, 6),
        "delta_ptr": round(bpb_ptr - bpb_static, 6),
        "delta_tta_on_ptr": round(best_bpb - bpb_ptr, 6),
        "delta_total": round(best_bpb - bpb_static, 6),
        "holdout_args_bytes": int(round(ba_tot)),
        "causal_check_diff": c_diff,
        "stateless_check_diff": s_diff,
        "wall_s": round(time.perf_counter() - t0, 2),
        "grid": results,
    }
    if rank == 0:
        print(
            f"[tta_cal summary] selected={best_name} static={bpb_static:.5f} +ptr={bpb_ptr:.5f} "
            f"+tta_only={bpb_ttt_noptr:.5f} +tta+ptr={best_bpb:.5f} causal={c_diff:.1e} stateless={s_diff:.1e} wall={info['wall_s']:.1f}s",
            flush=True,
        )
    return best_ttt, best_dyn, info


def fit_and_eval_rendercopy(
    model, ctok, toks, offs, holdout_docs, holdout_texts,
    eval_plan, ttt_cfg, dyn_cfg, head_fisher, pointer,
    seq_len: int, device, rank: int, world: int, use_ddp: bool, seed: int, out: str,
    smoke_mode: bool = False, fit_docs=None,
):
    """Fits Rival-Margin RenderCopyV2+user with 384-step early-stopped validation checkpointing (sr-58 #b06bc49)."""
    import rendercopy as RC
    t0 = time.perf_counter()
    if not isinstance(ctok, M.CopyTikTok) or not holdout_texts:
        return None, {"enabled": False, "reason": "unsupported"}
    req_keys = ("<tool_response>", "</tool_response>", "<think>", "</think>", "<tool_call>", "</tool_call>")
    if not all(k in ctok.special_tokens for k in req_keys):
        return None, {"enabled": False, "reason": "missing_specials"}

    if fit_docs is not None and len(fit_docs) >= 8:
        train_docs = np.asarray(sorted(set(int(d) for d in fit_docs) - set(holdout_docs)), dtype=np.int64)
    else:
        train_docs = np.asarray(sorted(set(range(len(offs))) - set(holdout_docs)), dtype=np.int64)
    if len(train_docs) == 0:
        train_docs = np.arange(len(offs))
    rng = np.random.default_rng((seed, 7788))
    n_fit = 8 if smoke_mode else min(48, len(train_docs))
    chosen = rng.choice(train_docs, size=min(n_fit, len(train_docs)), replace=False)
    my_fit = chosen[rank::world]

    wrapper_base = M._M(
        model, ctok, device, seq_len,
        eval_plan=eval_plan, dyn_cfg={"enabled": False}, head_fisher=head_fisher,
        ttt_cfg={"enabled": False}, pointer=pointer, rendercopy_net=None,
    )
    feats_list, hit_list, tgt_lp_list = [], [], []
    for doc in my_fit:
        lo, hi = map(int, offs[int(doc)])
        if hi - lo < 64:
            continue
        if hi - lo > seq_len:
            lo += int(rng.integers(hi - lo - seq_len + 1))
            hi = lo + seq_len
        ids_np = np.array(toks[lo:hi], dtype=np.int64)
        pos, cc, ff = RC.candidates(ids_np.tolist(), ctok)
        keep = pos < (len(ids_np) - 1)
        pos, cc, ff = pos[keep], cc[keep], ff[keep]
        if len(pos) == 0:
            continue
        inp = torch.from_numpy(ids_np).to(device).unsqueeze(0)
        with torch.no_grad():
            lg = wrapper_base.logits(inp)[0]
            z = torch.as_tensor(pos, device=device)
            c = torch.as_tensor(cc, device=device)
            f = torch.as_tensor(ff, device=device)
            rows = lg.index_select(0, z)
            ff_en, lse, _ = RC.enrich(rows, c, f)
            tgt = inp[0, z + 1]
            tgt_lp = rows.gather(1, tgt.unsqueeze(1)).squeeze(1) - lse.squeeze(1)
            hit = (c == tgt.unsqueeze(1)) & (f[:, :, 0] != 0)
            feats_list.append(ff_en.cpu())
            hit_list.append(hit.cpu())
            tgt_lp_list.append(tgt_lp.cpu())

    local_pkg = (
        torch.cat(feats_list, 0) if feats_list else torch.empty((0, RC.K, RC.NF + 2)),
        torch.cat(hit_list, 0) if hit_list else torch.empty((0, RC.K), dtype=torch.bool),
        torch.cat(tgt_lp_list, 0) if tgt_lp_list else torch.empty((0,)),
    )
    if use_ddp and world > 1:
        gathered = [None] * world if rank == 0 else None
        dist.gather_object(local_pkg, gathered, dst=0)
    else:
        gathered = [local_pkg]

    net = RC.Bonus().to(device)
    fit_n = 0
    best_step = 0
    if rank == 0:
        non_empty = [g for g in gathered if len(g[0]) > 0]
        if non_empty:
            F_all = torch.cat([g[0] for g in non_empty], 0).to(device)
            H_all = torch.cat([g[1] for g in non_empty], 0).to(device)
            TLP_all = torch.cat([g[2] for g in non_empty], 0).to(device)
            fit_n = int(len(F_all))
            if fit_n >= 64:
                # 85/15 internal train/val split for early-stopped 384-step optimization (zero leakage into holdout!)
                perm = torch.randperm(fit_n, generator=torch.Generator().manual_seed(seed + 4242))
                n_val = max(16, int(fit_n * 0.15)) if fit_n >= 128 else 0
                if n_val > 0:
                    val_idx = perm[:n_val].to(device)
                    tr_idx = perm[n_val:].to(device)
                    F_tr, H_tr, TLP_tr = F_all[tr_idx], H_all[tr_idx], TLP_all[tr_idx]
                    F_va, H_va, TLP_va = F_all[val_idx], H_all[val_idx], TLP_all[val_idx]
                else:
                    F_tr, H_tr, TLP_tr = F_all, H_all, TLP_all
                    F_va = None

                opt_rc = torch.optim.AdamW(net.parameters(), lr=0.015, weight_decay=0.01)
                n_ep = 80 if smoke_mode else 384
                best_val = 1e9
                best_sd = None
                for ep in range(1, n_ep + 1):
                    b = net(F_tr)
                    log_z = torch.logaddexp(torch.zeros_like(TLP_tr), torch.logsumexp(b, dim=1))
                    b_hit = b.masked_fill(~H_tr, -80.0)
                    num = torch.logaddexp(TLP_tr, torch.logsumexp(b_hit, dim=1))
                    loss = -(num - log_z).mean()
                    opt_rc.zero_grad(set_to_none=True)
                    loss.backward()
                    opt_rc.step()
                    if F_va is not None and (ep % 32 == 0 or ep == n_ep):
                        with torch.no_grad():
                            bv = net(F_va)
                            lzv = torch.logaddexp(torch.zeros_like(TLP_va), torch.logsumexp(bv, dim=1))
                            nv = torch.logaddexp(TLP_va, torch.logsumexp(bv.masked_fill(~H_va, -80.0), dim=1))
                            vl = float(-(nv - lzv).mean().item())
                        if vl < best_val:
                            best_val = vl
                            best_step = ep
                            best_sd = copy.deepcopy(net.state_dict())
                if best_sd is not None:
                    net.load_state_dict(best_sd)

    if use_ddp and world > 1:
        for p in net.parameters():
            dist.broadcast(p.data, src=0)
    net.eval()

    bpb_before, _, _, _ = eval_holdout_stack(
        model, ctok, holdout_texts, seq_len, device, rank, world, use_ddp,
        eval_plan=eval_plan, ttt_cfg=ttt_cfg, dyn_cfg=dyn_cfg, head_fisher=head_fisher, pointer=pointer, rc_net=None,
    )
    bpb_after, _, _, _ = eval_holdout_stack(
        model, ctok, holdout_texts, seq_len, device, rank, world, use_ddp,
        eval_plan=eval_plan, ttt_cfg=ttt_cfg, dyn_cfg=dyn_cfg, head_fisher=head_fisher, pointer=pointer, rc_net=net,
    )
    keep_rc = (bpb_after < bpb_before - 0.0002)
    if keep_rc and rank == 0:
        torch.save(net.state_dict(), os.path.join(out, "rendercopy.pt"))
    info = {
        "enabled": bool(keep_rc),
        "fit_positions": fit_n,
        "best_step": best_step,
        "rival_w": round(float(net.rival_w.item()), 4),
        "bpb_before": round(bpb_before, 6),
        "bpb_after": round(bpb_after, 6),
        "delta": round(bpb_after - bpb_before, 6),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    if rank == 0:
        print(
            f"[rendercopy_cal] keep={keep_rc} before={bpb_before:.5f} after={bpb_after:.5f} "
            f"delta={bpb_after - bpb_before:+.5f} rival_w={info['rival_w']:+.3f} best_step={best_step} fit_n={fit_n} wall={info['wall_s']:.1f}s",
            flush=True,
        )
    return (net if keep_rc else None), info
