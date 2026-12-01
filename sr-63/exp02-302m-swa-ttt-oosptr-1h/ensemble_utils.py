"""Tail-SWA holdout selection + Probability-Space Diverse Ensemble calibration & causality verification."""
import math
import time
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from nanotb.score import assistant_spans, model_output_mask, span_bytes, tool_args_spans, tool_call_spans
import model as M
from deep_mlp_ttt import dyn_swiglu_head_eval


def balanced_doc_indices(texts: list, rank: int, world: int) -> list:
    """Serpentine length-balanced sharding of holdout docs across DDP ranks to prevent rank-imbalance stalls."""
    n = len(texts)
    if world <= 1 or n == 0:
        return list(range(n))
    order = sorted(range(n), key=lambda i: (-len(texts[i]), i))
    mine = []
    for pos, d_idx in enumerate(order):
        blk, rem = divmod(pos, world)
        owner = rem if (blk % 2 == 0) else (world - 1 - rem)
        if owner == rank:
            mine.append(d_idx)
    return mine


def parse_ensemble_specs(spec_str: str, args) -> list:
    """Parses `--ensemble_specs` into a list of member config dicts.

    Format (semicolon-separated members):
      `layers:mlp_dim:window_schedule:budget_frac[:lr_mult[:w_args_synth]]`
    Example:
      `"20:3072:1024,2048,4096,8192,2048,-1:0.50:1.0:1.24;16:4096:512,1024,2048,4096,-1:0.50:1.0:1.30"`
    When empty, returns a single member matching CLI defaults.
    """
    s = (spec_str or "").strip()
    if not s:
        return [{
            "layers": int(args.layers),
            "mlp_dim": int(args.mlp_dim),
            "window_schedule": str(args.window_schedule),
            "budget_frac": 1.0,
            "lr_mult": float(args.lr_mult),
            "w_args_synth": float(args.w_args_synth),
            "seed_shift": 0,
        }]
    out = []
    for idx, part in enumerate(s.split(";")):
        part = part.strip()
        if not part:
            continue
        toks = [x.strip() for x in part.split(":")]
        if len(toks) < 4:
            raise ValueError(f"Invalid ensemble member spec #{idx}: {part!r}")
        layers = int(toks[0])
        mlp_dim = int(toks[1])
        win_sched = toks[2]
        bfrac = float(toks[3])
        lr_m = float(toks[4]) if len(toks) > 4 and toks[4] else float(args.lr_mult)
        w_syn = float(toks[5]) if len(toks) > 5 and toks[5] else float(args.w_args_synth)
        out.append({
            "layers": layers,
            "mlp_dim": mlp_dim,
            "window_schedule": win_sched,
            "budget_frac": max(1e-3, bfrac),
            "lr_mult": lr_m,
            "w_args_synth": w_syn,
            "seed_shift": idx * 1009,
        })
    if not out:
        raise ValueError("Empty --ensemble_specs")
    tot = sum(m["budget_frac"] for m in out)
    for m in out:
        m["budget_frac"] /= tot
    return out


@torch.no_grad()
def eval_static_holdout_bpb(
    model,
    ctok: M.CopyTikTok,
    holdout_texts: list,
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    smoke_mode: bool = False,
) -> tuple:
    """Fast 8-GPU paired static `tool_args BPB` evaluator on unseen holdout docs (for Tail-SWA vs Final selection)."""
    if not holdout_texts:
        return float("inf"), 0.0
    n_docs = len(holdout_texts)
    eos_id = int(model.c["eos_id"])
    eot_id = int(model.c.get("eot_id", -1))
    if eot_id < 0:
        et = ctok.token_to_id("<|eot_id|>")
        eot_id = -1 if et is None else int(et)
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = M.rope_tables(seq_len, r_dim, model.c["rope_theta"], device)
    W_dt = model.lm_head.weight.detach()
    ln2 = math.log(2.0)

    acc = torch.zeros(2, dtype=torch.float64, device=device)  # [bits, bytes]
    for d_idx in balanced_doc_indices(holdout_texts, rank, world):
        text = holdout_texts[d_idx]
        if not text:
            continue
        if smoke_mode and len(text) > seq_len * 24:
            text = text[:seq_len * 24]
        ids_list = ctok.encode(text)
        if len(ids_list) < 2:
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
        acc[1] += float(a_bytes)
        S = max(1, seq_len // 2)
        lo, prev = 0, 0
        n_tok = len(ids_list)
        while lo < n_tok:
            hi = min(lo + seq_len, n_tok)
            sf = max(1, prev - lo)
            win_ids = ids_list[lo:hi]
            win_mask = a_mask[lo:hi]
            if len(win_ids) > sf and bool(win_mask[sf:].any()):
                ids_2d = torch.tensor([win_ids], dtype=torch.long, device=device)
                cu, _, pos, dk = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
                cos = rope_cos.index_select(0, pos)
                sin = rope_sin.index_select(0, pos)
                ids_1d = ids_2d.reshape(-1)
                lp = torch.log1p(pos.to(torch.float32) * (1.0 / 16.0))
                sl = (~dk) | (ids_1d == eot_id) if eot_id >= 0 else (~dk)
                h = model.hidden(ids_1d, cos, sin, dk, cu, max(1, len(win_ids)), log_pos=lp, sink_local=sl)
                sel_pos = np.flatnonzero(win_mask[sf:len(win_ids)]) + sf
                sel_t = torch.from_numpy(sel_pos.astype(np.int64)).to(device)
                h_sel = h.index_select(0, sel_t - 1)
                tgt_sel = ids_1d.index_select(0, sel_t)
                logits_sel = (h_sel @ W_dt.to(h_sel.dtype).t()).float()
                bits = F.cross_entropy(logits_sel, tgt_sel, reduction="sum").double() / ln2
                acc[0] += float(bits.item())
            if hi == n_tok:
                break
            prev = hi
            lo += S

    if use_ddp:
        dist.all_reduce(acc, op=dist.ReduceOp.SUM)
    tot_bits, tot_bytes = float(acc[0].item()), float(acc[1].item())
    if tot_bytes <= 0.0:
        return float("inf"), 0.0
    return tot_bits / tot_bytes, tot_bytes


def calibrate_ensemble_mix(
    members: list,
    ctok: M.CopyTikTok,
    holdout_texts: list,
    seq_len: int,
    role_tbl: dict,
    bij_lut: torch.Tensor,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    smoke_mode: bool = False,
) -> dict:
    """Fits exact probability-space convex weights `w_k` and per-member temperatures `tau_k`
    on unseen `holdout_texts` (with each member's calibrated TTT active!).

    Objective (strictly minimized on scored `tool_args` tokens across all 8 GPUs):
      `log_p_ens = logsumexp_k( log(w_k) + log_softmax(logits_k / tau_k, dim=-1) )`
    Updates `mem["weight"]` and `mem["temp"]` in-place.
    """
    t0 = time.perf_counter()
    K = len(members)
    if K <= 1 or not holdout_texts:
        return {"status": "skipped", "K": K, "cal_s": 0.0}

    n_docs = len(holdout_texts)
    eos_id = int(members[0]["model"].c["eos_id"])
    eot_id = int(members[0]["model"].c.get("eot_id", -1))
    if eot_id < 0:
        et = ctok.token_to_id("<|eot_id|>")
        eot_id = -1 if et is None else int(et)
    V = int(members[0]["model"].c["vocab"])
    ln2 = math.log(2.0)

    max_sel_rank = 2048 if smoke_mode else 12288
    sel_logits = [[] for _ in range(K)]
    sel_tgts = []
    tot_bytes_loc = 0.0
    n_sel_loc = 0

    with torch.no_grad():
        for d_idx in balanced_doc_indices(holdout_texts, rank, world):
            if n_sel_loc >= max_sel_rank:
                break
            text = holdout_texts[d_idx]
            if not text:
                continue
            if smoke_mode and len(text) > seq_len * 24:
                text = text[:seq_len * 24]
            ids_list = ctok.encode(text)
            if len(ids_list) < 2:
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
            tot_bytes_loc += float(a_bytes)
            S = max(1, seq_len // 2)
            lo, prev = 0, 0
            n_tok = len(ids_list)
            while lo < n_tok:
                hi = min(lo + seq_len, n_tok)
                sf = max(1, prev - lo)
                win_ids = ids_list[lo:hi]
                win_mask = a_mask[lo:hi]
                if len(win_ids) > sf and bool(win_mask[sf:].any()):
                    sel_pos = np.flatnonzero(win_mask[sf:len(win_ids)]) + sf
                    if n_sel_loc + len(sel_pos) > max_sel_rank:
                        rem = max_sel_rank - n_sel_loc
                        if rem <= 0:
                            break
                        sel_pos = sel_pos[:rem]
                    ids_2d = torch.tensor([win_ids], dtype=torch.long, device=device)
                    cu, _, pos, dk = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
                    ids_1d = ids_2d.reshape(-1)
                    lp = torch.log1p(pos.to(torch.float32) * (1.0 / 16.0))
                    sl = (~dk) | (ids_1d == eot_id) if eot_id >= 0 else (~dk)
                    sel_t = torch.from_numpy(sel_pos.astype(np.int64)).to(device)
                    tgt_sel = ids_1d.index_select(0, sel_t)
                    sel_tgts.append(tgt_sel)
                    n_sel_loc += len(sel_pos)

                    role_cache = {}
                    for k_i, mem in enumerate(members):
                        mod = mem["model"]
                        dcfg = mem["dyn_cfg"]
                        cos = mem["rope"][0].index_select(0, pos)
                        sin = mem["rope"][1].index_select(0, pos)
                        eta_sum = (
                            float(dcfg.get("eta_ultra", 0.0))
                            + float(dcfg.get("eta_fast", 0.0))
                            + float(dcfg.get("eta_slow", 0.0))
                            + float(dcfg.get("lr_head", 0.0))
                            + float(dcfg.get("lr_mlp", 0.0))
                        )
                        use_dyn = bool(dcfg.get("enabled", False)) and eta_sum > 0.0 and len(win_ids) > int(dcfg.get("chunk", 128))
                        if use_dyn:
                            x_mid, h_mlp = mod.hidden(
                                ids_1d, cos, sin, dk, cu, max(1, len(win_ids)),
                                log_pos=lp, sink_local=sl, return_pre_final_mlp=True,
                            )
                            wti = round(float(dcfg.get("w_think_ident", 0.12)), 6)
                            if wti not in role_cache:
                                w_np, reset_np = M.compute_causal_role_and_reset(win_ids, role_tbl, w_think_ident=wti)
                                w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
                                role_cache[wti] = (w_tgt, w_np, reset_np)
                            w_tgt, w_np, reset_np = role_cache[wti]
                            logits_all = dyn_swiglu_head_eval(
                                mod, x_mid, h_mlp, ids_1d, w_tgt, w_np, reset_np,
                                mem["head_fisher"], mem["mlp_v_chunk"], dcfg,
                                bij_lut=bij_lut, return_hidden=False,
                            )
                            lk = logits_all.index_select(0, sel_t - 1).to(torch.float16)
                            del logits_all
                        else:
                            h = mod.hidden(ids_1d, cos, sin, dk, cu, max(1, len(win_ids)), log_pos=lp, sink_local=sl)
                            h_sel = h.index_select(0, sel_t - 1)
                            W_dt = mod.lm_head.weight.detach().to(h_sel.dtype)
                            lk = (h_sel @ W_dt.t()).to(torch.float16)
                        sel_logits[k_i].append(lk)
                if hi == n_tok or n_sel_loc >= max_sel_rank:
                    break
                prev = hi
                lo += S

    has_loc = len(sel_tgts) > 0
    if has_loc:
        tgt_cat = torch.cat(sel_tgts, dim=0)
        L_cat = [torch.cat(sel_logits[k_i], dim=0) for k_i in range(K)]
        bytes_loc = float(ctok.pb_lens[tgt_cat.detach().cpu().numpy()].sum())
    else:
        tgt_cat = torch.zeros(0, dtype=torch.long, device=device)
        L_cat = [torch.zeros((0, V), dtype=torch.float16, device=device) for _ in range(K)]
        bytes_loc = 0.0

    # 1. Measure individual member BPBs and uniform ensemble BPB
    stats = torch.zeros(K + 3, dtype=torch.float64, device=device)
    stats[K + 1] = bytes_loc
    stats[K + 2] = float(tgt_cat.numel())
    with torch.no_grad():
        if tgt_cat.numel() > 0:
            log_w_u = -math.log(float(K))
            ens_lp_u = None
            for k_i in range(K):
                nll_k = 0.0
                for i in range(0, tgt_cat.numel(), 1024):
                    lk = L_cat[k_i][i:i + 1024].float()
                    lp_k = F.log_softmax(lk, dim=-1)
                    tg = tgt_cat[i:i + 1024]
                    nll_k += float(F.nll_loss(lp_k, tg, reduction="sum").double().item())
                stats[k_i] = nll_k / ln2
            nll_u = 0.0
            for i in range(0, tgt_cat.numel(), 1024):
                tg = tgt_cat[i:i + 1024]
                acc_lp = F.log_softmax(L_cat[0][i:i + 1024].float(), dim=-1) + log_w_u
                for k_i in range(1, K):
                    acc_lp = torch.logaddexp(acc_lp, F.log_softmax(L_cat[k_i][i:i + 1024].float(), dim=-1) + log_w_u)
                nll_u += float(F.nll_loss(acc_lp, tg, reduction="sum").double().item())
            stats[K] = nll_u / ln2

    if use_ddp:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)

    tot_bytes = float(stats[K + 1].item())
    tot_toks = float(stats[K + 2].item())
    if tot_bytes <= 0.0 or tot_toks <= 0.0:
        for mem in members:
            mem["weight"] = 1.0 / float(K)
            mem["temp"] = 1.0
        return {"status": "zero_bytes", "K": K, "cal_s": round(time.perf_counter() - t0, 2)}

    indiv_bpb = [float(stats[k_i].item()) / tot_bytes for k_i in range(K)]
    unif_bpb = float(stats[K].item()) / tot_bytes

    # 2. Fit (alpha_k, log_tau_k) (only 2K scalars!) via distributed Adam on exact probability-space NLL
    alpha = torch.zeros(K, dtype=torch.float32, device=device, requires_grad=True)
    log_tau = torch.zeros(K, dtype=torch.float32, device=device, requires_grad=True)
    opt_mix = torch.optim.Adam([alpha, log_tau], lr=0.05)

    n_opt_steps = 25 if smoke_mode else 60
    best_bpb = unif_bpb
    best_w = [1.0 / float(K)] * K
    best_tau = [1.0] * K

    for step_m in range(n_opt_steps):
        opt_mix.zero_grad(set_to_none=True)
        w_prob = torch.softmax(alpha, dim=0)
        log_w = torch.log_softmax(alpha, dim=0)
        tau = torch.exp(log_tau.clamp(-0.30, 0.30))
        loss_loc = torch.zeros((), dtype=torch.float32, device=device)
        if tgt_cat.numel() > 0:
            for i in range(0, tgt_cat.numel(), 1024):
                tg = tgt_cat[i:i + 1024]
                acc_lp = F.log_softmax(L_cat[0][i:i + 1024].float() / tau[0], dim=-1) + log_w[0]
                for k_i in range(1, K):
                    acc_lp = torch.logaddexp(
                        acc_lp,
                        F.log_softmax(L_cat[k_i][i:i + 1024].float() / tau[k_i], dim=-1) + log_w[k_i],
                    )
                loss_loc = loss_loc + F.nll_loss(acc_lp, tg, reduction="sum")
        # Gentle prior toward uniform weights + unit temperature to prevent overfitting 2K scalars
        reg = (1.0 / float(max(1, world))) * (log_tau.square().sum() + 0.05 * alpha.square().sum())
        (loss_loc / max(1.0, tot_toks) + reg / max(1.0, tot_toks)).backward()
        if use_ddp:
            g_pair = torch.cat([alpha.grad.detach(), log_tau.grad.detach()])
            dist.all_reduce(g_pair, op=dist.ReduceOp.SUM)
            alpha.grad.copy_(g_pair[:K])
            log_tau.grad.copy_(g_pair[K:])
        # Exact holdout BPB evaluation before step
        nll_t = torch.tensor([float(loss_loc.detach().item())], dtype=torch.float64, device=device)
        if use_ddp:
            dist.all_reduce(nll_t, op=dist.ReduceOp.SUM)
        cur_bpb = (float(nll_t.item()) / ln2) / tot_bytes
        if cur_bpb < best_bpb - 1e-6:
            best_bpb = cur_bpb
            best_w = [float(x) for x in w_prob.detach().cpu().tolist()]
            best_tau = [float(x) for x in tau.detach().cpu().tolist()]
        opt_mix.step()

    if use_ddp:
        b_pkg = [best_w, best_tau, best_bpb]
        dist.broadcast_object_list(b_pkg, src=0)
        best_w, best_tau, best_bpb = b_pkg

    for k_i, mem in enumerate(members):
        mem["weight"] = round(best_w[k_i], 6)
        mem["temp"] = round(best_tau[k_i], 6)

    del L_cat, tgt_cat
    if device.type == "cuda":
        torch.cuda.empty_cache()

    info = {
        "status": "calibrated",
        "K": K,
        "val_tokens": int(round(tot_toks)),
        "val_bytes": int(round(tot_bytes)),
        "indiv_bpb": [round(x, 6) for x in indiv_bpb],
        "best_single_bpb": round(min(indiv_bpb), 6),
        "uniform_ens_bpb": round(unif_bpb, 6),
        "fitted_ens_bpb": round(best_bpb, 6),
        "ens_gain_vs_best_single": round(min(indiv_bpb) - best_bpb, 6),
        "weights": [round(x, 4) for x in best_w],
        "temps": [round(x, 4) for x in best_tau],
        "cal_s": round(time.perf_counter() - t0, 2),
    }
    if rank == 0:
        print(
            f"[ensemble_mix holdout] indiv={info['indiv_bpb']} unif={unif_bpb:.5f} fitted={best_bpb:.5f} "
            f"gain_vs_best={info['ens_gain_vs_best_single']:+.5f} w={info['weights']} tau={info['temps']} "
            f"cal_s={info['cal_s']:.1f}s",
            flush=True,
        )
    return info


def verify_ensemble_causality(
    members: list,
    ctok: M.CopyTikTok,
    device: torch.device,
    seq_len: int,
    pointer=None,
) -> float:
    """Exact prefix-perturbation causality check for `_EnsembleM` (with `<eos>`, `<tool_call>`, and non-chunk-aligned `cut`)."""
    max_chunk = max(max(64, int(m["dyn_cfg"].get("chunk", 128))) for m in members)
    T_chk = min(int(seq_len), max(max_chunk * 3 + 73, 640))
    if T_chk < 16:
        return 0.0
    wrap = M._EnsembleM(members, ctok, device, seq_len, pointer=pointer)
    g = torch.Generator().manual_seed(4343)
    V = int(members[0]["model"].c["vocab"])
    x = torch.randint(0, max(2, V - 8), (1, T_chk), generator=g, dtype=torch.long)
    if T_chk > 96:
        x[0, T_chk // 3] = int(members[0]["model"].c["eos_id"])
    tc_en = ctok.token_to_id("<tool_call>")
    if tc_en is not None and T_chk > 64:
        x[0, 12] = int(tc_en)
        if T_chk > 128:
            x[0, T_chk // 3 + 5] = int(tc_en)
    y = x.clone()
    cut = T_chk // 2 + 17
    y[:, cut:] = torch.randint(0, max(2, V - 8), (1, T_chk - cut), generator=g, dtype=torch.long)
    lx = wrap.logits(x)[:, :cut]
    ly = wrap.logits(y)[:, :cut]
    return float((lx - ly).abs().max().item())
