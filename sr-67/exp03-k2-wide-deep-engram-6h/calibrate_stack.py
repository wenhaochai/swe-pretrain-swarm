"""In-clock 8-GPU holdout calibration for Tail-SWA, DeepCausalTTT (`last_mlp` & `top_k`), SessionPointer v2, and rendercopy.

Strictly trains/calibrates ONLY on `/data/train` (with 16 unseen-repo holdout docs excluded from tokenizer, trunk,
pointer, and rendercopy fitting). Never reads `/data/dev`.
"""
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


def _eval_doc_args_nll(wrapper: M._M, text: str, seq_len: int):
    ids = wrapper.tokenize(text)
    if len(ids) < 2:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    offs = wrapper.token_offsets(text)
    offs_np = np.asarray(offs, dtype=np.int64)
    a_spans = assistant_spans(text)
    tc_spans = tool_call_spans(text, a_spans)
    spans = tool_args_spans(text, tc_spans)
    args_mask = model_output_mask(text, offs_np, spans) if spans else np.zeros(len(ids), dtype=bool)
    # Score one representative seq_len window containing tool_args (prefix if it has args, else first args span)
    t0 = time.perf_counter()
    nll_args = 0.0
    byt_args = 0.0
    nll_all = 0.0
    byt_all = 0.0
    nz_args = np.flatnonzero(args_mask)
    if len(nz_args) > 0 and int(nz_args[0]) >= seq_len:
        end = min(len(ids), max(seq_len, int(nz_args[0]) + max(64, seq_len // 4)))
        start = max(0, end - seq_len)
    else:
        start = 0
        end = min(len(ids), seq_len)
    for start, end in [(start, end)]:
        if end - start < 2:
            break
        sl_ids = ids[start:end]
        sl_offs = offs[start:end]
        sl_mask = args_mask[start:end]
        inp = torch.tensor(sl_ids, dtype=torch.long, device=wrapper.device).unsqueeze(0)
        with torch.no_grad():
            lg = wrapper.logits(inp)[0]  # [L, V]
            lp = F.log_softmax(lg[:-1].float(), dim=-1)
            tgt = inp[0, 1:]
            tok_nll = (-lp.gather(1, tgt.unsqueeze(1)).squeeze(1)).cpu().numpy()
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
    ttt_cfg=None, ttt_gref=None, dyn_cfg=None, head_fisher=None, pointer=None, rc_net=None,
):
    wrapper = M._M(
        model, ctok, device, seq_len,
        dyn_cfg=(dyn_cfg if dyn_cfg is not None else {"enabled": False}),
        head_fisher=head_fisher,
        ttt_cfg=ttt_cfg, ttt_gref=ttt_gref,
        pointer=pointer, rendercopy_net=rc_net,
    )
    my_docs = holdout_texts[rank::world]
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
    bpb_args = (na / max(1.0, ba)) / ln2
    bpb_all = (nl / max(1.0, bl)) / ln2
    mean_ms = ms_tot / max(1.0, n_docs)
    return bpb_args, bpb_all, ba, mean_ms


def verify_causal_quick(wrapper, text: str, max_len: int = 2048):
    """Hardened strict-causality check: tests BOTH suffix-perturbation AND prefix-truncation (including cut < chunk)."""
    max_len = min(int(max_len), int(wrapper.context))
    ids = wrapper.tokenize(text)[:max_len]
    if len(ids) < 64:
        return 0.0
    cut = len(ids) // 2
    x1 = torch.tensor(ids, dtype=torch.long, device=wrapper.device).unsqueeze(0)
    x2 = x1.clone()
    V = int(wrapper.members[0].model.c["vocab"]) if hasattr(wrapper, "members") else int(wrapper.model.c["vocab"])
    x2[0, cut:] = (x2[0, cut:] + 137) % max(2, V - 16)
    with torch.no_grad():
        lg1 = wrapper.logits(x1)[0].float()
        l1 = F.log_softmax(lg1[:cut], dim=-1)
        l2 = F.log_softmax(wrapper.logits(x2)[0, :cut].float(), dim=-1)
        d_pert = float((l1 - l2).abs().max().item())
        # Also test strict prefix truncation (short cut < chunk AND mid cut across chunks)
        short_cut = min(96, cut)
        l_short = F.log_softmax(wrapper.logits(x1[:, :short_cut])[0].float(), dim=-1)
        d_short = float((l1[:short_cut] - l_short).abs().max().item())
        l_mid = F.log_softmax(wrapper.logits(x1[:, :cut])[0].float(), dim=-1)
        d_mid = float((l1 - l_mid).abs().max().item())
    return max(d_pert, d_short, d_mid)


def calibrate_deep_ttt(
    model, ctok, holdout_texts, ttt_gref, head_fisher, pointer,
    seq_len: int, device, rank: int, world: int, use_ddp: bool,
    smoke_mode: bool = False, max_overhead_s: float = 55.0,
    include_3ts_dyn: bool = True,
):
    t0 = time.perf_counter()
    off_ttt = {"enabled": False}
    off_dyn = {"enabled": False, "lr_head": 0.0}
    if not holdout_texts:
        return off_ttt, off_dyn, {"status": "no_holdout"}

    # 1. Measure static baseline (with & without pointer)
    bpb_static, bpb_static_all, ba_tot, ms_static = eval_holdout_stack(
        model, ctok, holdout_texts, seq_len, device, rank, world, use_ddp,
        ttt_cfg=off_ttt, dyn_cfg=off_dyn, pointer=None,
    )
    if pointer is not None:
        bpb_ptr, _, _, ms_ptr = eval_holdout_stack(
            model, ctok, holdout_texts, seq_len, device, rank, world, use_ddp,
            ttt_cfg=off_ttt, dyn_cfg=off_dyn, pointer=pointer,
        )
    else:
        bpb_ptr, ms_ptr = bpb_static, ms_static

    # 2TS / 3TS Spherical-Conjugate Head DynEval presets (incl. gentle chunk=512 xxlow/xlow/low for strong <0.115 trunks)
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
    dyn_2ts_128 = dict(
        enabled=True, head_mode="sph_multits", chunk=128,
        eta_ultra=0.0, eta_fast=0.3384, eta_slow=0.1128,
        dec_ultra=0.28, dec_fast=0.085, dec_slow=0.006,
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

    cands = []
    if smoke_mode:
        if include_3ts_dyn:
            cands.append(("sph_2ts_c128_mid", off_ttt, dyn_2ts_128))
            cands.append((
                "combo_mlp8_2ts128",
                dict(enabled=True, mode="last_mlp", chunk=128, eta_mlp=0.0008, eta_head=0.0, decay=0.04, max_drift=0.04, flush_calls=True, ptr_use_static_h=True),
                dyn_2ts_128,
            ))
        cands.append((
            "last_mlp_e8e8_c256",
            dict(enabled=True, mode="last_mlp", chunk=256, eta_mlp=0.0008, eta_head=0.0008, decay=0.04, max_drift=0.04, flush_calls=True, ptr_use_static_h=True),
            off_dyn,
        ))
    else:
        # Family 1: Zero-Autograd 2TS/3TS Spherical Head DynEval (causal_diff=0.0; covers xlow/low/mid for strong trunks)
        if include_3ts_dyn:
            cands.extend([
                ("sph_2ts_c512_xxlow", off_ttt, dyn_2ts_512_xxlow),
                ("sph_2ts_c512_xlow", off_ttt, dyn_2ts_512_xlow),
                ("sph_2ts_c512_low", off_ttt, dyn_2ts_512_low),
                ("sph_2ts_c512", off_ttt, dyn_2ts_512),
                ("sph_2ts_c256_low", off_ttt, dyn_2ts_256_low),
                ("sph_2ts_c256", off_ttt, dyn_2ts_256),
                ("sph_3ts_c512_low", off_ttt, dyn_3ts_512_low),
                ("sph_3ts_c256_nc", off_ttt, dyn_3ts_256_nc),
            ])
        # Family 2: Pure DeepCausalTTT (`last_mlp` SwiGLU+Head, h_static preserved for Pointer)
        cands.extend([
            ("last_mlp_e2e2_c512", dict(enabled=True, mode="last_mlp", chunk=512, eta_mlp=0.0002, eta_head=0.0002, decay=0.04, max_drift=0.04, flush_calls=True, ptr_use_static_h=True), off_dyn),
            ("last_mlp_e4e4_c512", dict(enabled=True, mode="last_mlp", chunk=512, eta_mlp=0.0004, eta_head=0.0004, decay=0.04, max_drift=0.04, flush_calls=True, ptr_use_static_h=True), off_dyn),
        ])
        # Family 3: SYNERGY COMBO (Fast `last_mlp` SwiGLU TTT [eta_head=0, ptr_use_static_h=True] -> 2TS/3TS Head)
        if include_3ts_dyn:
            cands.extend([
                (
                    "combo_mlp2_2ts512_xxlow",
                    dict(enabled=True, mode="last_mlp", chunk=512, eta_mlp=0.0002, eta_head=0.0, decay=0.04, max_drift=0.04, flush_calls=True, ptr_use_static_h=True),
                    dyn_2ts_512_xxlow,
                ),
                (
                    "combo_mlp2_2ts512_xlow",
                    dict(enabled=True, mode="last_mlp", chunk=512, eta_mlp=0.0002, eta_head=0.0, decay=0.04, max_drift=0.04, flush_calls=True, ptr_use_static_h=True),
                    dyn_2ts_512_xlow,
                ),
                (
                    "combo_mlp2_2ts512_low",
                    dict(enabled=True, mode="last_mlp", chunk=512, eta_mlp=0.0002, eta_head=0.0, decay=0.04, max_drift=0.04, flush_calls=True, ptr_use_static_h=True),
                    dyn_2ts_512_low,
                ),
                (
                    "combo_mlp4_2ts512_low",
                    dict(enabled=True, mode="last_mlp", chunk=512, eta_mlp=0.0004, eta_head=0.0, decay=0.04, max_drift=0.04, flush_calls=True, ptr_use_static_h=True),
                    dyn_2ts_512_low,
                ),
                (
                    "combo_mlp4_2ts512",
                    dict(enabled=True, mode="last_mlp", chunk=512, eta_mlp=0.0004, eta_head=0.0, decay=0.04, max_drift=0.04, flush_calls=True, ptr_use_static_h=True),
                    dyn_2ts_512,
                ),
                (
                    "combo_mlp4_2ts256_low",
                    dict(enabled=True, mode="last_mlp", chunk=256, eta_mlp=0.0004, eta_head=0.0, decay=0.04, max_drift=0.04, flush_calls=True, ptr_use_static_h=True),
                    dyn_2ts_256_low,
                ),
                (
                    "combo_mlp4_3ts512_low",
                    dict(enabled=True, mode="last_mlp", chunk=512, eta_mlp=0.0004, eta_head=0.0, decay=0.04, max_drift=0.04, flush_calls=True, ptr_use_static_h=True),
                    dyn_3ts_512_low,
                ),
            ])

    best_name = "off"
    best_ttt = dict(off_ttt)
    best_dyn = dict(off_dyn)
    best_bpb = bpb_ptr
    best_dyn_only_name = "off"
    best_dyn_only = dict(off_dyn)
    best_dyn_only_bpb = bpb_ptr
    results = []

    for name, tcfg, dcfg in cands:
        bpb_c, bpb_all_c, _, ms_c = eval_holdout_stack(
            model, ctok, holdout_texts, seq_len, device, rank, world, use_ddp,
            ttt_cfg=tcfg, ttt_gref=ttt_gref, dyn_cfg=dcfg, head_fisher=head_fisher, pointer=pointer,
        )
        # Estimated extra scoring time across 495 dev sessions on 8 GPUs
        est_extra_s = max(0.0, (ms_c - ms_ptr)) * 495.0 / (8.0 * 1000.0)
        results.append({
            "name": name, "bpb": round(bpb_c, 6), "delta_vs_ptr": round(bpb_c - bpb_ptr, 6),
            "ms_doc": round(ms_c, 1), "est_dev_extra_s": round(est_extra_s, 1),
        })
        if rank == 0:
            print(
                f"[tta_cal] {name:22s} bpb={bpb_c:.5f} (d_ptr={bpb_c - bpb_ptr:+.5f}, d_stat={bpb_c - bpb_static:+.5f}) "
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

    # Also measure winning TTA WITHOUT pointer for clean paired ablation!
    bpb_ttt_noptr = bpb_static
    is_active = bool(best_ttt.get("enabled", False)) or bool(best_dyn.get("enabled", False))
    if is_active:
        # Strict causal safety verification on rank 0 (with graceful fallback to pure-3TS if combo ever drifts)
        def _check_causal(t_cfg, d_cfg):
            cd = 0.0
            if rank == 0:
                w_chk = M._M(
                    model, ctok, device, seq_len,
                    dyn_cfg=d_cfg, head_fisher=head_fisher,
                    ttt_cfg=t_cfg, ttt_gref=ttt_gref, pointer=pointer,
                )
                cd = verify_causal_quick(w_chk, holdout_texts[0])
            ct = torch.tensor([cd], dtype=torch.float32, device=device)
            if use_ddp and world > 1:
                dist.broadcast(ct, src=0)
            return float(ct.item())

        c_diff = _check_causal(best_ttt, best_dyn)
        if c_diff > 1e-4:
            if bool(best_ttt.get("enabled", False)) and bool(best_dyn_only.get("enabled", False)):
                c_dyn = _check_causal(off_ttt, best_dyn_only)
                if c_dyn <= 1e-4:
                    if rank == 0:
                        print(
                            f"[tta_cal] WARNING {best_name} causal_diff={c_diff:.2e} > 1e-4; "
                            f"gracefully falling back to pure-3TS {best_dyn_only_name} (causal={c_dyn:.2e})!",
                            flush=True,
                        )
                    best_name = f"{best_dyn_only_name}_fallback"
                    best_ttt = dict(off_ttt)
                    best_dyn = dict(best_dyn_only)
                    best_bpb = best_dyn_only_bpb
                    c_diff = c_dyn
                else:
                    if rank == 0:
                        print(f"[tta_cal] WARNING causal_diff={c_diff:.2e} & dyn={c_dyn:.2e} > 1e-4; disabling TTA!", flush=True)
                    best_name = "off_causal_guard"
                    best_ttt = dict(off_ttt)
                    best_dyn = dict(off_dyn)
                    best_bpb = bpb_ptr
                    c_diff = c_dyn
            else:
                if rank == 0:
                    print(f"[tta_cal] WARNING causal_diff={c_diff:.2e} > 1e-4; disabling TTA!", flush=True)
                best_name = "off_causal_guard"
                best_ttt = dict(off_ttt)
                best_dyn = dict(off_dyn)
                best_bpb = bpb_ptr

        if (bool(best_ttt.get("enabled", False)) or bool(best_dyn.get("enabled", False))) and pointer is not None:
            bpb_ttt_noptr, _, _, _ = eval_holdout_stack(
                model, ctok, holdout_texts, seq_len, device, rank, world, use_ddp,
                ttt_cfg=best_ttt, ttt_gref=ttt_gref, dyn_cfg=best_dyn, head_fisher=head_fisher, pointer=None,
            )
    else:
        c_diff = 0.0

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
        "wall_s": round(time.perf_counter() - t0, 2),
        "grid": results,
    }
    if rank == 0:
        print(
            f"[tta_cal summary] selected={best_name} static={bpb_static:.5f} +ptr={bpb_ptr:.5f} "
            f"+tta_only={bpb_ttt_noptr:.5f} +tta+ptr={best_bpb:.5f} causal={c_diff:.1e} wall={info['wall_s']:.1f}s",
            flush=True,
        )
    return best_ttt, best_dyn, info


def fit_and_eval_rendercopy(
    model, ctok, toks, offs, holdout_docs, holdout_texts,
    ttt_cfg, ttt_gref, dyn_cfg, head_fisher, pointer,
    seq_len: int, device, rank: int, world: int, use_ddp: bool, seed: int, out: str,
    smoke_mode: bool = False, fit_docs=None,
):
    t0 = time.perf_counter()
    if not isinstance(ctok, M.CopyTikTok) or not holdout_texts:
        return None, {"enabled": False, "reason": "unsupported"}
    req_keys = ("<tool_response>", "</tool_response>", "<think>", "</think>", "<tool_call>", "</tool_call>")
    if not all(k in ctok.special_tokens for k in req_keys):
        return None, {"enabled": False, "reason": "missing_specials"}

    # Fit rendercopy.Bonus on unseen-repo ptr_fit_docs (zero multi-epoch memorization bias) when available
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
        dyn_cfg={"enabled": False}, head_fisher=head_fisher,
        ttt_cfg={"enabled": False}, pointer=pointer, rendercopy_net=None,
    )
    feats_list, lp_list, hit_list, lse_list, tgt_lp_list = [], [], [], [], []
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
            ff_en, lse, lp = RC.enrich(rows, c, f)
            tgt = inp[0, z + 1]
            tgt_lp = rows.gather(1, tgt.unsqueeze(1)).squeeze(1) - lse.squeeze(1)
            hit = (c == tgt.unsqueeze(1)) & (f[:, :, 0] != 0)
            feats_list.append(ff_en.cpu())
            lp_list.append(lp.cpu())
            hit_list.append(hit.cpu())
            tgt_lp_list.append(tgt_lp.cpu())

    local_pkg = (
        torch.cat(feats_list, 0) if feats_list else torch.empty((0, RC.K, RC.NF + 2)),
        torch.cat(lp_list, 0) if lp_list else torch.empty((0, RC.K)),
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
    if rank == 0:
        F_all = torch.cat([g[0] for g in gathered if len(g[0]) > 0], 0).to(device) if any(len(g[0]) > 0 for g in gathered) else torch.empty((0, RC.K, RC.NF + 2), device=device)
        LP_all = torch.cat([g[1] for g in gathered if len(g[1]) > 0], 0).to(device) if len(F_all) > 0 else None
        H_all = torch.cat([g[2] for g in gathered if len(g[2]) > 0], 0).to(device) if len(F_all) > 0 else None
        TLP_all = torch.cat([g[3] for g in gathered if len(g[3]) > 0], 0).to(device) if len(F_all) > 0 else None
        fit_n = int(len(F_all))
        if fit_n >= 64:
            opt_rc = torch.optim.AdamW(net.parameters(), lr=0.015, weight_decay=0.01)
            n_ep = 60 if smoke_mode else 240
            for _ in range(n_ep):
                b = net(F_all)
                # Exact normalized log-prob after rendercopy additive mass `exp(b_k)` on candidate tokens:
                # Z_new = 1 + sum_{k valid} exp(b_k); log Z_new = logaddexp(0, logsumexp(b))
                log_z = torch.logaddexp(torch.zeros_like(TLP_all), torch.logsumexp(b, dim=1))
                # If target matches any candidate k: log(exp(tgt_lp) + sum_{k: c_k==tgt} exp(b_k)) - log_z
                b_hit = b.masked_fill(~H_all, -80.0)
                num = torch.logaddexp(TLP_all, torch.logsumexp(b_hit, dim=1))
                loss = -(num - log_z).mean()
                opt_rc.zero_grad(set_to_none=True)
                loss.backward()
                opt_rc.step()

    if use_ddp and world > 1:
        for p in net.parameters():
            dist.broadcast(p.data, src=0)
    net.eval()

    # Evaluate on unseen holdout docs ON TOP of the exact selected (trunk + ttt + dyn + pointer) stack!
    bpb_before, _, _, _ = eval_holdout_stack(
        model, ctok, holdout_texts, seq_len, device, rank, world, use_ddp,
        ttt_cfg=ttt_cfg, ttt_gref=ttt_gref, dyn_cfg=dyn_cfg, head_fisher=head_fisher, pointer=pointer, rc_net=None,
    )
    bpb_after, _, _, _ = eval_holdout_stack(
        model, ctok, holdout_texts, seq_len, device, rank, world, use_ddp,
        ttt_cfg=ttt_cfg, ttt_gref=ttt_gref, dyn_cfg=dyn_cfg, head_fisher=head_fisher, pointer=pointer, rc_net=net,
    )
    keep_rc = (bpb_after < bpb_before - 0.0002)
    if keep_rc and rank == 0:
        torch.save(net.state_dict(), os.path.join(out, "rendercopy.pt"))
    info = {
        "enabled": bool(keep_rc),
        "fit_positions": fit_n,
        "bpb_before": round(bpb_before, 6),
        "bpb_after": round(bpb_after, 6),
        "delta": round(bpb_after - bpb_before, 6),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    if rank == 0:
        print(
            f"[rendercopy_cal] keep={keep_rc} before={bpb_before:.5f} after={bpb_after:.5f} "
            f"delta={bpb_after - bpb_before:+.5f} fit_n={fit_n} wall={info['wall_s']:.1f}s",
            flush=True,
        )
    return (net if keep_rc else None), info


def calibrate_ensemble(
    members, holdout_texts, seq_len: int, device, rank: int, world: int, use_ddp: bool,
):
    """Jointly calibrate per-member temperatures and convex mixture weights on unseen holdout docs."""
    K = len(members)
    if K <= 1 or not holdout_texts:
        return [1.0] * K, [1.0] * K, {"status": "trivial"}

    import itertools
    T_GRID = (0.90, 0.95, 1.00, 1.05, 1.10, 1.15)
    nT = len(T_GRID)
    t0 = time.perf_counter()
    my_docs = holdout_texts[rank::world]
    local_lps = []  # each [M_pos, K, nT]
    local_bytes = []
    for txt in my_docs:
        ids = members[0].tokenize(txt)
        if len(ids) < 2:
            continue
        offs = members[0].token_offsets(txt)
        offs_np = np.asarray(offs, dtype=np.int64)
        a_spans = assistant_spans(txt)
        tc_spans = tool_call_spans(txt, a_spans)
        spans = tool_args_spans(txt, tc_spans)
        args_mask = model_output_mask(txt, offs_np, spans) if spans else np.zeros(len(ids), dtype=bool)
        nz_args = np.flatnonzero(args_mask)
        if len(nz_args) == 0:
            continue
        if int(nz_args[0]) >= seq_len:
            end = min(len(ids), max(seq_len, int(nz_args[0]) + max(64, seq_len // 4)))
            start = max(0, end - seq_len)
        else:
            start = 0
            end = min(len(ids), seq_len)
        if end - start < 2:
            continue
        sl_ids = ids[start:end]
        sl_offs = offs[start:end]
        sl_mask = args_mask[start:end]
        sel = [k for k in range(len(sl_ids) - 1) if sl_mask[k + 1]]
        if not sel:
            continue
        inp = torch.tensor(sl_ids, dtype=torch.long, device=device).unsqueeze(0)
        tgt = inp[0, 1:]
        sel_t = torch.tensor(sel, dtype=torch.long, device=device)
        tgt_sel = tgt.index_select(0, sel_t)
        per_m = []
        with torch.no_grad():
            for m in members:
                lg_sel = m.logits(inp)[0, :-1].float().index_select(0, sel_t)  # [M_pos, V]
                per_t = []
                for temp in T_GRID:
                    lgt = lg_sel if abs(temp - 1.0) < 1e-6 else (lg_sel * (1.0 / temp))
                    lp = F.log_softmax(lgt, dim=-1)
                    per_t.append(lp.gather(1, tgt_sel.unsqueeze(1)).squeeze(1).cpu())
                per_m.append(torch.stack(per_t, dim=1))  # [M_pos, nT]
        local_lps.append(torch.stack(per_m, dim=1))  # [M_pos, K, nT]
        nb_sum = sum(
            len(txt[sl_offs[k + 1][0]:sl_offs[k + 1][1]].encode("utf-8"))
            for k in sel if sl_offs[k + 1][1] > sl_offs[k + 1][0]
        )
        local_bytes.append(float(nb_sum))

    loc_pkg = (
        torch.cat(local_lps, 0) if local_lps else torch.empty((0, K, nT), dtype=torch.float32),
        float(sum(local_bytes)),
    )
    if use_ddp and world > 1:
        gathered = [None] * world if rank == 0 else None
        dist.gather_object(loc_pkg, gathered, dst=0)
    else:
        gathered = [loc_pkg]

    best_w = [1.0 / K] * K
    best_temps = [1.0] * K
    info = {"member_bpb": [], "ens_bpb": None, "weights": best_w, "temps": best_temps}
    if rank == 0:
        chunks = [g[0] for g in gathered if len(g[0]) > 0]
        tot_b = sum(g[1] for g in gathered)
        if chunks and tot_b > 0:
            LP_all = torch.cat(chunks, 0).double()  # [N, K, nT]
            ln2 = math.log(2.0)
            idx_1 = T_GRID.index(1.00)
            m_bpbs = [float((-LP_all[:, j, idx_1].sum().item() / tot_b) / ln2) for j in range(K)]

            def _opt_weights(LP_mat):
                w_logits = torch.zeros(K, dtype=torch.float64, requires_grad=True)
                opt_w = torch.optim.Adam([w_logits], lr=0.15)
                for _ in range(120):
                    lw = F.log_softmax(w_logits, dim=0)
                    loss = -torch.logsumexp(LP_mat + lw.unsqueeze(0), dim=1).mean()
                    opt_w.zero_grad()
                    loss.backward()
                    opt_w.step()
                with torch.no_grad():
                    w_opt = F.softmax(w_logits, dim=0).tolist()
                    lw = F.log_softmax(w_logits, dim=0)
                    ens_nll = float((-torch.logsumexp(LP_mat + lw.unsqueeze(0), dim=1).sum().item()))
                    return w_opt, (ens_nll / tot_b) / ln2

            # Baseline: unit temperature T=1.0 for all members
            w_unit, bpb_unit = _opt_weights(LP_all[:, :, idx_1])
            best_w = [float(x) for x in w_unit]
            best_temps = [1.0] * K
            best_bpb = bpb_unit

            # Joint temperature + weight search (exact for K <= 3; coordinate descent for K > 3)
            if K <= 3:
                combos = list(itertools.product(range(nT), repeat=K))
            else:
                # Per-member best individual temperature first, then joint weight optimization
                best_ti = [int(np.argmin([-LP_all[:, j, ti].sum().item() for ti in range(nT)])) for j in range(K)]
                combos = [tuple(best_ti)]
            for comb in combos:
                LP_c = torch.stack([LP_all[:, j, comb[j]] for j in range(K)], dim=1)
                w_c, bpb_c = _opt_weights(LP_c)
                if bpb_c < best_bpb - 0.00010:
                    best_bpb = bpb_c
                    best_w = [float(x) for x in w_c]
                    best_temps = [float(T_GRID[ti]) for ti in comb]

            info = {
                "member_bpb": [round(x, 6) for x in m_bpbs],
                "ens_bpb_unit_temp": round(bpb_unit, 6),
                "ens_bpb": round(best_bpb, 6),
                "gain_vs_best_member": round(best_bpb - min(m_bpbs), 6),
                "weights": [round(x, 4) for x in best_w],
                "temps": [round(x, 3) for x in best_temps],
                "wall_s": round(time.perf_counter() - t0, 2),
            }
            print(
                f"[ens_cal] members={[round(x, 5) for x in m_bpbs]} unit_T={bpb_unit:.5f} "
                f"ens={best_bpb:.5f} (gain={best_bpb - min(m_bpbs):+.5f}) weights={info['weights']} temps={info['temps']}",
                flush=True,
            )

    wt_t = torch.tensor(best_w + best_temps, dtype=torch.float32, device=device)
    if use_ddp and world > 1:
        dist.broadcast(wt_t, src=0)
    wt_list = [float(x) for x in wt_t.tolist()]
    return wt_list[:K], wt_list[K:], info

