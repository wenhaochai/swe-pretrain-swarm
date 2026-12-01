"""Distributed training + holdout validation + causality gating for SessionPointerV2.

Fits SessionPointerV2 directly on top of the calibrated Dynamic Evaluation logits
(`dyn_logits_last_mlp_and_head` or `dyn_logits_from_h_static`), ensuring zero
distribution shift between DynEval and Pointer stacking.
"""
import math
import os
import time
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import model as M
from pointer_v2 import SessionPointerV2, tables_v2, causal_region_tags


def _compute_base_h_and_logits(
    model: M.CopyFormer,
    ids_1d: torch.Tensor,
    ids_list: list,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    role_tbl: dict,
    bij_lut,
    head_fisher,
    dyn_cfg: dict,
    eos_id: int,
    eot_id: int,
):
    """Run CopyFormer trunk + calibrated DynEval (if active) strictly causally.
    Returns `(h_for_ptr [T, D], base_logits [T, V] fp32)`.
    """
    dev = ids_1d.device
    T = ids_1d.shape[0]
    ids_2d = ids_1d.unsqueeze(0)
    cu, mx, dk, lp, sm, cos, sin = M.doc_boundaries_and_meta(ids_2d, eos_id, rope_cos, rope_sin, eot_id=eot_id)

    eta_sum = (
        float(dyn_cfg.get("eta_ultra", 0.0))
        + float(dyn_cfg.get("eta_fast", 0.0))
        + float(dyn_cfg.get("eta_slow", 0.0))
        + float(dyn_cfg.get("lr_head", 0.0))
        + float(dyn_cfg.get("lr_mlp", 0.0))
    )
    use_dyn = bool(dyn_cfg.get("enabled", False)) and eta_sum > 0.0 and T > int(dyn_cfg.get("chunk", 128))
    use_mlp = use_dyn and (float(dyn_cfg.get("lr_mlp", 0.0)) > 0.0)

    with torch.no_grad():
        if not use_dyn:
            h = model.hidden(ids_1d, cos, sin, dk, lp, sm, cu, mx).detach()
            W = model.lm_head.weight.to(h.dtype)
            out = torch.empty((T, W.shape[0]), dtype=torch.float32, device=dev)
            for i in range(0, T, 4096):
                out[i : i + 4096] = (h[i : i + 4096] @ W.t()).float()
            return h, out

        w_think_ident = float(dyn_cfg.get("w_think_ident", 0.12))
        w_np, reset_np = M.compute_causal_role_and_reset(ids_list, role_tbl, w_think_ident=w_think_ident)
        w_tgt = torch.from_numpy(w_np).to(device=dev, dtype=torch.float32)
        if use_mlp:
            x_pre = model.hidden(ids_1d, cos, sin, dk, lp, sm, cu, mx, stop_before_last_mlp=True).detach()
            out, h = M.dyn_logits_last_mlp_and_head(
                model, x_pre, ids_1d, w_tgt, w_np, reset_np, head_fisher, dyn_cfg, bij_lut=bij_lut,
            )
            return h.detach(), out.detach()
        else:
            h = model.hidden(ids_1d, cos, sin, dk, lp, sm, cu, mx).detach()
            Wh0 = model.lm_head.weight.detach().float()
            out = M.dyn_logits_from_h_static(
                Wh0, h, ids_1d, w_tgt, w_np, reset_np, head_fisher, dyn_cfg, bij_lut=bij_lut,
            )
            return h, out.detach()


def fit_pointer_v2(
    model: M.CopyFormer,
    ctok: M.CopyTikTok,
    toks,
    cats,
    offs,
    canon_lut,
    dyn_cfg: dict,
    head_fisher,
    rank: int,
    world: int,
    seed: int,
    holdout_docs: list,
    out_dir: str,
    n_iters: int = 192,
    k_dim: int = 128,
):
    t0 = time.perf_counter()
    device = model.embed.weight.device
    dim = int(model.c["hidden"])
    T = int(model.c["seq_len"])
    V = int(model.c["vocab"])
    eos_id = int(model.c["eos_id"])
    eot_id = int(model.c.get("eot_id", -1))

    keys_lut, em_lut = tables_v2(ctok, canon_lut)
    head = SessionPointerV2(dim, keys_lut, em_lut, k_dim=k_dim).to(device)
    if world > 1:
        for p in head.parameters():
            dist.broadcast(p.data, src=0)

    lr_max = 2.5e-3
    lr_min = 2.5e-4
    optim = torch.optim.AdamW(head.parameters(), lr=lr_max, weight_decay=5e-3, fused=(device.type == "cuda"))
    rope_cos, rope_sin = M.rope_tables(T + 4, int(model.c["rope_dim"]), float(model.c["rope_theta"]), device)

    role_tbl = M.build_vocab_role_tables(ctok, V, model.c.get("bos_id", M.BOS_ID), eos_id)
    if eot_id < 0:
        eot_id = int(role_tbl.get("eot_id", -1))
    _, bij_np, _, _ = M.build_transducer_conjugate_tables(ctok, V)
    bij_lut = torch.from_numpy(bij_np).to(device=device, dtype=torch.long) if bool((bij_np >= 0).any()) else None

    tc_en = ctok.token_to_id("<tool_call>")
    tc_ex = ctok.token_to_id("</tool_call>")
    tr_en = ctok.token_to_id("<tool_response>")
    tr_ex = ctok.token_to_id("</tool_response>")
    tc_en = -1 if tc_en is None else int(tc_en)
    tc_ex = -1 if tc_ex is None else int(tc_ex)
    tr_en = -1 if tr_en is None else int(tr_en)
    tr_ex = -1 if tr_ex is None else int(tr_ex)

    holdout_set = set(int(d) for d in holdout_docs)
    n_docs_tot = len(offs)
    train_docs = np.asarray([d for d in range(n_docs_tot) if d not in holdout_set], dtype=np.int64)
    if len(train_docs) == 0:
        train_docs = np.arange(n_docs_tot, dtype=np.int64)
    rng = np.random.default_rng((int(seed), 9187, int(rank)))

    # 1. Fit SessionPointerV2 on train_docs (excluding holdout_docs)
    head.train()
    for it in range(int(n_iters)):
        # Cosine LR decay
        frac = float(it) / float(max(1, n_iters - 1))
        lr_cur = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * frac))
        optim.param_groups[0]["lr"] = lr_cur

        # Prefer documents containing real tool-arg tokens (cat 6 or 7)
        ids_np = qi = None
        for _try in range(8):
            doc = int(rng.choice(train_docs))
            lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
            if hi - lo > T:
                lo += int(rng.integers(0, hi - lo - T + 1))
                hi = lo + T
            if hi - lo < 4:
                continue
            tags = np.asarray(cats[lo + 1 : hi])
            cand_qi = np.flatnonzero((tags == 6) | (tags == 7))
            if len(cand_qi) >= 16 or _try == 7:
                ids_np = np.asarray(toks[lo:hi], dtype=np.int64)
                qi = cand_qi
                break
        if ids_np is None:
            lo, hi = int(offs[0, 0]), min(int(offs[0, 1]), int(offs[0, 0]) + T)
            ids_np = np.asarray(toks[lo:hi], dtype=np.int64)
            tags = np.asarray(cats[lo + 1 : hi])
            qi = np.flatnonzero((tags == 6) | (tags == 7))
        ids_list = ids_np.tolist()
        ids = torch.from_numpy(ids_np).to(device)
        if len(qi) < 4:
            qi = np.arange(max(1, len(ids) - 1), dtype=np.int64)

        h, base_logits = _compute_base_h_and_logits(
            model, ids, ids_list, rope_cos, rope_sin, role_tbl, bij_lut, head_fisher, dyn_cfg, eos_id, eot_id,
        )
        _, src_kind, doc_id = causal_region_tags(ids, tc_en, tc_ex, tr_en, tr_ex, eot_id, eos_id)

        for _ in range(3):
            q_sz = min(192, max(16, len(qi)))
            ix_np = rng.choice(qi, size=q_sz, replace=(len(qi) < q_sz))
            ix = torch.from_numpy(ix_np).to(device=device, dtype=torch.long)
            lm_sub = base_logits.index_select(0, ix)
            tgt = ids.index_select(0, ix + 1)
            state = head.prepare(ids, h, src_kind, doc_id)
            nll, base_nll = head(ids, h, ix, lm_sub, state, target=tgt)
            loss = nll.mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            if world > 1:
                grad = torch.cat([
                    p.grad.flatten() if p.grad is not None else torch.zeros(p.numel(), device=p.device, dtype=p.dtype)
                    for p in head.parameters()
                ])
                dist.all_reduce(grad, op=dist.ReduceOp.AVG)
                offset = 0
                for p in head.parameters():
                    n_p = p.numel()
                    g_sl = grad[offset : offset + n_p].view_as(p)
                    if p.grad is None:
                        p.grad = g_sl.clone()
                    else:
                        p.grad.copy_(g_sl)
                    offset += n_p
            torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
            optim.step()

        if it % 48 == 0 and rank == 0:
            print(
                f"[pointer_v2] it={it:3d}/{n_iters} lr={lr_cur:.5f} "
                f"nll={nll.detach().mean().item():.4f} base={base_nll.detach().mean().item():.4f}",
                flush=True,
            )

    # 2. Exact holdout evaluation on unseen holdout_docs (every tool-arg token!)
    head.eval()
    val_docs = list(holdout_docs)[rank::world]
    stats = torch.zeros(4, dtype=torch.float64, device=device)  # [ptr_bits, base_bits, n_toks, n_bytes]
    ln2 = math.log(2.0)
    pb_lens = ctok.pb_lens

    with torch.no_grad():
        for doc in val_docs:
            lo_d, hi_d = int(offs[doc, 0]), int(offs[doc, 1])
            if hi_d - lo_d < 4:
                continue
            # Evaluate single 32K window (tail-focused if longer, matching judge stride coverage)
            n_doc = hi_d - lo_d
            S = max(1, T // 2)
            lo = 0
            prev = 0
            while lo < n_doc:
                hi = min(lo + T, n_doc)
                sf = max(1, prev - lo)
                w_lo, w_hi = lo_d + lo, lo_d + hi
                tags_w = np.asarray(cats[w_lo:w_hi])
                arg_mask = (tags_w == 6) | (tags_w == 7)
                if (hi - lo) > sf and bool(arg_mask[sf:].any()):
                    ids_np = np.asarray(toks[w_lo:w_hi], dtype=np.int64)
                    ids_list = ids_np.tolist()
                    ids = torch.from_numpy(ids_np).to(device)
                    h, base_logits = _compute_base_h_and_logits(
                        model, ids, ids_list, rope_cos, rope_sin, role_tbl, bij_lut, head_fisher, dyn_cfg, eos_id, eot_id,
                    )
                    call_pos, src_kind, doc_id = causal_region_tags(ids, tc_en, tc_ex, tr_en, tr_ex, eot_id, eos_id)
                    ptr_logits = base_logits.clone()
                    if call_pos.numel() > 0:
                        state = head.prepare(ids, h, src_kind, doc_id)
                        for ix in call_pos.split(128):
                            n = ix.numel()
                            if n == 0:
                                continue
                            ix_pad = F.pad(ix, (0, 128 - n)) if n < 128 else ix
                            m = head(ids, h, ix_pad, base_logits.index_select(0, ix_pad), state)
                            ptr_logits[ix] = m[:n]

                    sel_np = arg_mask[sf : hi - lo]
                    sel = torch.from_numpy(sel_np).to(device=device, dtype=torch.bool)
                    tgt = ids[sf : hi - lo]
                    base_bits = F.cross_entropy(base_logits[sf - 1 : hi - lo - 1], tgt, reduction="none") / ln2
                    ptr_bits = F.cross_entropy(ptr_logits[sf - 1 : hi - lo - 1], tgt, reduction="none") / ln2
                    tgt_sel_np = ids_np[sf : hi - lo][sel_np]
                    stats[0] += ptr_bits[sel].double().sum()
                    stats[1] += base_bits[sel].double().sum()
                    stats[2] += float(sel.sum().item())
                    stats[3] += float(pb_lens[tgt_sel_np].sum())
                if hi == n_doc:
                    break
                prev = hi
                lo += S

    if world > 1:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)

    ptr_bits_tot, base_bits_tot, n_tok_tot, n_bytes_tot = stats.tolist()
    base_bpb = base_bits_tot / max(1.0, n_bytes_tot)
    ptr_bpb = ptr_bits_tot / max(1.0, n_bytes_tot)
    gain_bpb = base_bpb - ptr_bpb

    # 3. Strict prefix-perturbation causality check on rank 0
    cau_diff = 0.0
    if rank == 0:
        w_chk = M._M(model, ctok, device, T, dyn_cfg=dyn_cfg, head_fisher=head_fisher, pointer=head)
        w_chk.eval()
        doc0 = int(holdout_docs[0]) if len(holdout_docs) > 0 else 0
        lo0, hi0 = int(offs[doc0, 0]), min(int(offs[doc0, 1]), int(offs[doc0, 0]) + min(T, 512))
        seq_np = np.asarray(toks[lo0:hi0], dtype=np.int64)
        if len(seq_np) >= 64:
            cut = len(seq_np) // 2
            a = torch.from_numpy(seq_np).unsqueeze(0).to(device)
            b = a.clone()
            b[0, cut:] = (b[0, cut:] + 17) % V
            la = w_chk.logits(a)[0, :cut]
            lb = w_chk.logits(b)[0, :cut]
            cau_diff = float((la - lb).abs().max().item())

    enabled = bool(n_bytes_tot > 0 and gain_bpb > 1e-4 and math.isfinite(cau_diff) and cau_diff <= 1e-4)
    if world > 1:
        en_t = torch.tensor([1 if enabled else 0], dtype=torch.int32, device=device)
        dist.broadcast(en_t, src=0)
        enabled = bool(en_t.item())

    if rank == 0 and enabled:
        torch.save(head.state_dict(), os.path.join(out_dir, "pointer_v2.pt"))

    info = {
        "enabled": enabled,
        "base_bpb": round(base_bpb, 6),
        "ptr_bpb": round(ptr_bpb, 6),
        "gain_bpb": round(gain_bpb, 6),
        "n_tokens": int(round(n_tok_tot)),
        "n_bytes": int(round(n_bytes_tot)),
        "causal_max_diff": float(cau_diff),
        "fit_s": round(time.perf_counter() - t0, 2),
    }
    if rank == 0:
        print(f"[pointer_v2 holdout] {info}", flush=True)
    return (head if enabled else None), info
