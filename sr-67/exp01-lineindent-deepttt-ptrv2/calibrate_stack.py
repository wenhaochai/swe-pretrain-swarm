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
    # Match nanotb/score.py: score up to seq_len window (last seq_len tokens if longer, or prefix slices)
    t0 = time.perf_counter()
    nll_args = 0.0
    byt_args = 0.0
    nll_all = 0.0
    byt_all = 0.0
    for start in range(0, len(ids) - 1, seq_len):
        end = min(len(ids), start + seq_len)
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
        if byt_args > 0 or start >= seq_len:
            break
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return nll_args, byt_args, nll_all, byt_all, dt_ms


def eval_holdout_stack(
    model, ctok, holdout_texts, seq_len: int, device, rank: int, world: int, use_ddp: bool,
    ttt_cfg=None, ttt_gref=None, head_fisher=None, pointer=None, rc_net=None,
):
    wrapper = M._M(
        model, ctok, device, seq_len,
        dyn_cfg={"enabled": False}, head_fisher=head_fisher,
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


def verify_causal_quick(wrapper: M._M, text: str, max_len: int = 384):
    """Fast strict-causality sanity check on a real holdout prefix."""
    ids = wrapper.tokenize(text)[:max_len]
    if len(ids) < 64:
        return 0.0
    cut = len(ids) // 2
    x1 = torch.tensor(ids, dtype=torch.long, device=wrapper.device).unsqueeze(0)
    x2 = x1.clone()
    V = int(wrapper.model.c["vocab"])
    x2[0, cut:] = (x2[0, cut:] + 137) % max(2, V - 16)
    with torch.no_grad():
        l1 = F.log_softmax(wrapper.logits(x1)[0, :cut].float(), dim=-1)
        l2 = F.log_softmax(wrapper.logits(x2)[0, :cut].float(), dim=-1)
    return float((l1 - l2).abs().max().item())


def calibrate_deep_ttt(
    model, ctok, holdout_texts, ttt_gref, head_fisher, pointer,
    seq_len: int, device, rank: int, world: int, use_ddp: bool,
    smoke_mode: bool = False, max_overhead_s: float = 45.0,
):
    t0 = time.perf_counter()
    if not holdout_texts:
        return {"enabled": False}, {"status": "no_holdout"}

    # 1. Measure static baseline (with & without pointer)
    bpb_static, bpb_static_all, ba_tot, ms_static = eval_holdout_stack(
        model, ctok, holdout_texts, seq_len, device, rank, world, use_ddp,
        ttt_cfg={"enabled": False}, pointer=None,
    )
    if pointer is not None:
        bpb_ptr, _, _, ms_ptr = eval_holdout_stack(
            model, ctok, holdout_texts, seq_len, device, rank, world, use_ddp,
            ttt_cfg={"enabled": False}, pointer=pointer,
        )
    else:
        bpb_ptr, ms_ptr = bpb_static, ms_static

    if smoke_mode:
        cands = [
            ("last_mlp_e8e8_c256", dict(enabled=True, mode="last_mlp", chunk=256, eta_mlp=0.0008, eta_head=0.0008, decay=0.04, max_drift=0.04, flush_calls=True)),
            ("top3_e5e6_c512", dict(enabled=True, mode="top_k", top_k=3, chunk=512, eta_trunk=0.0005, eta_head=0.0006, decay=0.04, max_drift=0.04, flush_calls=True)),
        ]
    else:
        cands = [
            # Tier A: Zero-KV-recompute Last-Layer SwiGLU + lm_head (~5-12s over 495 dev sessions)
            ("last_mlp_e4e4_c256", dict(enabled=True, mode="last_mlp", chunk=256, eta_mlp=0.0004, eta_head=0.0004, decay=0.04, max_drift=0.04, flush_calls=True)),
            ("last_mlp_e8e8_c256", dict(enabled=True, mode="last_mlp", chunk=256, eta_mlp=0.0008, eta_head=0.0008, decay=0.04, max_drift=0.04, flush_calls=True)),
            ("last_mlp_e14e12_c256", dict(enabled=True, mode="last_mlp", chunk=256, eta_mlp=0.0014, eta_head=0.0012, decay=0.04, max_drift=0.04, flush_calls=True)),
            ("last_mlp_e20e15_c256", dict(enabled=True, mode="last_mlp", chunk=256, eta_mlp=0.0020, eta_head=0.0015, decay=0.05, max_drift=0.04, flush_calls=True)),
            ("last_mlp_e12e0_c256", dict(enabled=True, mode="last_mlp", chunk=256, eta_mlp=0.0012, eta_head=0.0, decay=0.04, max_drift=0.04, flush_calls=True)),
            ("last_mlp_e0e12_c256", dict(enabled=True, mode="last_mlp", chunk=256, eta_mlp=0.0, eta_head=0.0012, decay=0.04, max_drift=0.04, flush_calls=True)),
            ("last_mlp_e10e10_c512", dict(enabled=True, mode="last_mlp", chunk=512, eta_mlp=0.0010, eta_head=0.0010, decay=0.04, max_drift=0.04, flush_calls=True)),
            # Tier B: Non-Stale Top-K KV-Cached Upper Trunk + lm_head
            ("top3_e3e4_c512", dict(enabled=True, mode="top_k", top_k=3, chunk=512, eta_trunk=0.0003, eta_head=0.0004, decay=0.04, max_drift=0.04, flush_calls=True)),
            ("top3_e6e8_c512", dict(enabled=True, mode="top_k", top_k=3, chunk=512, eta_trunk=0.0006, eta_head=0.0008, decay=0.04, max_drift=0.04, flush_calls=True)),
            ("top3_e10e10_c512", dict(enabled=True, mode="top_k", top_k=3, chunk=512, eta_trunk=0.0010, eta_head=0.0010, decay=0.05, max_drift=0.04, flush_calls=True)),
            ("top3_e8e0_c512", dict(enabled=True, mode="top_k", top_k=3, chunk=512, eta_trunk=0.0008, eta_head=0.0, decay=0.04, max_drift=0.04, flush_calls=True)),
        ]

    best_name = "off"
    best_cfg = {"enabled": False}
    best_bpb = bpb_ptr
    results = []

    for name, cfg in cands:
        bpb_c, bpb_all_c, _, ms_c = eval_holdout_stack(
            model, ctok, holdout_texts, seq_len, device, rank, world, use_ddp,
            ttt_cfg=cfg, ttt_gref=ttt_gref, head_fisher=head_fisher, pointer=pointer,
        )
        # Estimated extra scoring time across 495 dev sessions on 8 GPUs
        est_extra_s = max(0.0, (ms_c - ms_ptr)) * 495.0 / (8.0 * 1000.0)
        results.append({
            "name": name, "bpb": round(bpb_c, 6), "delta_vs_ptr": round(bpb_c - bpb_ptr, 6),
            "ms_doc": round(ms_c, 1), "est_dev_extra_s": round(est_extra_s, 1),
        })
        if rank == 0:
            print(
                f"[ttt_cal] {name:22s} bpb={bpb_c:.5f} (d_ptr={bpb_c - bpb_ptr:+.5f}, d_stat={bpb_c - bpb_static:+.5f}) "
                f"ms/doc={ms_c:.1f} est_extra={est_extra_s:.1f}s",
                flush=True,
            )
        if bpb_c < best_bpb - 0.00025 and est_extra_s <= max_overhead_s:
            best_bpb = bpb_c
            best_name = name
            best_cfg = dict(cfg)

    # Also measure winning TTT WITHOUT pointer for clean paired ablation!
    bpb_ttt_noptr = bpb_static
    if best_cfg.get("enabled", False):
        if pointer is not None:
            bpb_ttt_noptr, _, _, _ = eval_holdout_stack(
                model, ctok, holdout_texts, seq_len, device, rank, world, use_ddp,
                ttt_cfg=best_cfg, ttt_gref=ttt_gref, head_fisher=head_fisher, pointer=None,
            )
        # Strict causal safety verification on rank 0
        c_diff = 0.0
        if rank == 0:
            w_chk = M._M(
                model, ctok, device, seq_len,
                ttt_cfg=best_cfg, ttt_gref=ttt_gref, head_fisher=head_fisher, pointer=pointer,
            )
            c_diff = verify_causal_quick(w_chk, holdout_texts[0])
        c_t = torch.tensor([c_diff], dtype=torch.float32, device=device)
        if use_ddp and world > 1:
            dist.broadcast(c_t, src=0)
        c_diff = float(c_t.item())
        if c_diff > 1e-4:
            if rank == 0:
                print(f"[ttt_cal] WARNING causal_diff={c_diff:.2e} > 1e-4; disabling TTT!", flush=True)
            best_name = "off_causal_guard"
            best_cfg = {"enabled": False}
            best_bpb = bpb_ptr
    else:
        c_diff = 0.0

    info = {
        "selected": best_name,
        "bpb_static": round(bpb_static, 6),
        "bpb_static_ptr": round(bpb_ptr, 6),
        "bpb_ttt_noptr": round(bpb_ttt_noptr, 6),
        "bpb_selected": round(best_bpb, 6),
        "delta_ptr": round(bpb_ptr - bpb_static, 6),
        "delta_ttt_on_ptr": round(best_bpb - bpb_ptr, 6),
        "delta_total": round(best_bpb - bpb_static, 6),
        "holdout_args_bytes": int(round(ba_tot)),
        "causal_check_diff": c_diff,
        "wall_s": round(time.perf_counter() - t0, 2),
        "grid": results,
    }
    if rank == 0:
        print(
            f"[ttt_cal summary] selected={best_name} static={bpb_static:.5f} +ptr={bpb_ptr:.5f} "
            f"+ttt_only={bpb_ttt_noptr:.5f} +ttt+ptr={best_bpb:.5f} causal={c_diff:.1e} wall={info['wall_s']:.1f}s",
            flush=True,
        )
    return best_cfg, info


def fit_and_eval_rendercopy(
    model, ctok, toks, offs, holdout_docs, holdout_texts,
    ttt_cfg, ttt_gref, head_fisher, pointer,
    seq_len: int, device, rank: int, world: int, use_ddp: bool, seed: int, out: str,
    smoke_mode: bool = False,
):
    t0 = time.perf_counter()
    if not isinstance(ctok, M.CopyTikTok) or not holdout_texts:
        return None, {"enabled": False, "reason": "unsupported"}
    req_keys = ("<tool_response>", "</tool_response>", "<think>", "</think>", "<tool_call>", "</tool_call>")
    if not all(k in ctok.special_tokens for k in req_keys):
        return None, {"enabled": False, "reason": "missing_specials"}

    # Fit rendercopy.Bonus on training docs (excluding holdout) using static+pointer base logits for speed
    train_docs = np.asarray(sorted(set(range(len(offs))) - set(holdout_docs)))
    if len(train_docs) == 0:
        train_docs = np.arange(len(offs))
    rng = np.random.default_rng((seed, 7788))
    n_fit = 8 if smoke_mode else 32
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

    # Evaluate on unseen holdout docs ON TOP of the exact selected (trunk + ttt + pointer) stack!
    bpb_before, _, _, _ = eval_holdout_stack(
        model, ctok, holdout_texts, seq_len, device, rank, world, use_ddp,
        ttt_cfg=ttt_cfg, ttt_gref=ttt_gref, head_fisher=head_fisher, pointer=pointer, rc_net=None,
    )
    bpb_after, _, _, _ = eval_holdout_stack(
        model, ctok, holdout_texts, seq_len, device, rank, world, use_ddp,
        ttt_cfg=ttt_cfg, ttt_gref=ttt_gref, head_fisher=head_fisher, pointer=pointer, rc_net=net,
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
