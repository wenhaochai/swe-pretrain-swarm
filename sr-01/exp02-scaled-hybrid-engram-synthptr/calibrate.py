"""Joint unseen-repo calibration cascade: Fused Spherical DynEval -> SessionPointer -> RenderCopy + Causality Guard."""
import math
import time
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import model as M
import rendercopy as R
from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans, model_output_mask, span_bytes


def verify_wrapper_causality(wrap, device: torch.device, seq_len: int) -> float:
    """Exact replica of `/task/nanotb/score.py:causal_check` on the FULL assembled `_M` wrapper
    (`LazyEngram + Hybrid SwiGLU Copy-GAU + Fused DynEval + Coalesced SessionPointer + RenderCopy`).
    """
    T = min(int(seq_len), 1536) if device.type == "cuda" else min(int(seq_len), 384)
    if T < 32:
        return 0.0
    sample = (
        "<|start_header_id|>user<|end_header_id|>\nFix `parse_header_block` in `pkg/parser.py`.\n<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n<think>\nInspect `pkg/parser.py` first.\n</think>\n"
        "<tool_call>\n{\"name\": \"str_replace_editor\", \"arguments\": {\"command\": \"view\", \"path\": \"pkg/parser.py\"}}\n</tool_call><|eot_id|>"
        "<|start_header_id|>tool<|end_header_id|>\n<tool_response>\n     1\tdef parse_header_block(raw_line):\n     2\t    return raw_line.strip()\n</tool_response><|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n<think>\nUpdate `parse_header_block`.\n</think>\n"
        "<tool_call>\n{\"name\": \"str_replace_editor\", \"arguments\": {\"command\": \"str_replace\", \"path\": \"pkg/parser.py\", "
        "\"old_str\": \"def parse_header_block(raw_line):\\n    return raw_line.strip()\", "
        "\"new_str\": \"def parse_header_block(raw_line):\\n    return raw_line.strip() if raw_line else ''\"}}\n</tool_call><|eot_id|>"
    )
    toks = wrap.tokenize(sample)
    while len(toks) < T:
        toks = toks + [int(wrap.eos_id)] + toks
    x = torch.tensor([toks[:T]], dtype=torch.long, device=device)
    p = T // 2
    x2 = x.clone()
    V = int(wrap.model.c["vocab"])
    x2[:, p + 1:] = (x2[:, p + 1:] + 19) % max(16, V - 32)
    with torch.no_grad():
        y1 = wrap.logits(x)
        y2 = wrap.logits(x2)
        y1_repeat = wrap.logits(x)
    cau_diff = float((y1[:, :p + 1] - y2[:, :p + 1]).abs().max().item())
    stateless_diff = float((y1 - y1_repeat).abs().max().item())
    return max(cau_diff, stateless_diff)


def calibrate_head_dyneval(
    model,
    ctok: M.CopyTikTok,
    head_fisher: torch.Tensor,
    cal_texts: list,
    seq_len: int,
    dyn_chunk: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    smoke_mode: bool = False,
):
    """Fast 8-GPU calibration of Fused Triton Multi-Timescale Spherical `lm_head` DynEval on unseen `cal_texts`.
    Caches `h_static` once per window -> 0 trunk recompute, < 2.2s wall across 8xH100.
    """
    t0 = time.perf_counter()
    static_cfg = {
        "name": "static",
        "enabled": False,
        "head_mode": "sph_multits",
        "chunk": int(dyn_chunk),
        "eta_ultra": 0.0,
        "eta_fast": 0.0,
        "eta_slow": 0.0,
        "gamma_conj": 0.0,
        "gamma_neg": 1.0,
        "r0_pow": 1.0,
        "lr_head": 0.0,
    }
    n_docs = len(cal_texts)
    if n_docs == 0:
        return static_cfg, {"status": "no_cal_docs", "cal_s": 0.0}

    candidates = [
        static_cfg,
        {"name": "2ts_256_mid", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "eta_ultra": 0.0, "eta_fast": 0.36, "eta_slow": 0.12, "dec_fast": 0.085, "dec_slow": 0.006, "max_rel_tan": 0.28, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "2ts_512_mid", "enabled": True, "head_mode": "sph_multits", "chunk": 512, "eta_ultra": 0.0, "eta_fast": 0.40, "eta_slow": 0.14, "dec_fast": 0.110, "dec_slow": 0.010, "max_rel_tan": 0.28, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "3ts_256_bal_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "eta_ultra": 0.26, "eta_fast": 0.36, "eta_slow": 0.15, "dec_ultra": 0.42, "dec_fast": 0.12, "dec_slow": 0.010, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "3ts_512_bal_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 512, "eta_ultra": 0.28, "eta_fast": 0.38, "eta_slow": 0.16, "dec_ultra": 0.50, "dec_fast": 0.15, "dec_slow": 0.012, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "3ts_256_tilt_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "eta_ultra": 0.30, "eta_fast": 0.34, "eta_slow": 0.14, "dec_ultra": 0.38, "dec_fast": 0.10, "dec_slow": 0.008, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 0.75, "r0_pow": 0.90},
    ]
    if smoke_mode:
        candidates = [candidates[0], candidates[1], candidates[3]]

    n_cand = len(candidates)
    w_helper = M._M(model, ctok, device, seq_len, dyn_cfg=static_cfg, head_fisher=head_fisher)
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = M.rope_tables(seq_len, r_dim, model.c["rope_theta"], device)
    eos_id = int(model.c["eos_id"])
    eot_id_h = int(w_helper.eot_id)
    ln2 = math.log(2.0)
    Wh0 = model.lm_head.weight.detach().float()
    min_doc_toks = 64 if smoke_mode else max(128, int(dyn_chunk))

    doc_bits = torch.zeros((n_cand, n_docs), dtype=torch.float64, device=device)
    doc_bytes = torch.zeros((n_docs,), dtype=torch.float64, device=device)

    # Build deterministic window worklist across ALL cal_texts on CPU, sort longest-first,
    # and shard by window (`work_items[rank::world]`) so all 8 ranks execute balanced token loads.
    bos_h = w_helper.bos_id
    L_win = max(2, seq_len - (1 if bos_h is not None else 0))
    S = max(1, L_win // 2)
    work_items = []
    for d_idx in range(n_docs):
        text = cal_texts[d_idx]
        if not text:
            continue
        if smoke_mode and len(text) > seq_len * 24:
            text = text[:seq_len * 24]
        ids_list = w_helper.tokenize(text)
        if len(ids_list) <= min_doc_toks:
            continue
        offs_list = w_helper.token_offsets(text)
        a_spans = tool_args_spans(text, tool_call_spans(text, assistant_spans(text)))
        a_bytes = span_bytes(text, a_spans)
        if a_bytes <= 0 or not offs_list:
            continue
        offs_np = np.asarray(offs_list, dtype=np.int64)
        a_mask = model_output_mask(text, offs_np, a_spans)
        if rank == 0:
            doc_bytes[d_idx] = float(a_bytes)
        lo, prev = 0, 0
        n_tok = len(ids_list)
        first_id = int(ids_list[0])
        n_w = 0
        while lo < n_tok and n_w < 6:
            hi = min(lo + L_win, n_tok)
            prepend = (bos_h is not None) and not (lo == 0 and first_id == bos_h)
            off = 1 if prepend else 0
            sf = max(1, prev - lo + off)
            win_ids_list = ([int(bos_h)] + ids_list[lo:hi]) if prepend else ids_list[lo:hi]
            win_mask_np = (np.concatenate([[False], a_mask[lo:hi]])) if prepend else a_mask[lo:hi]
            if len(win_ids_list) > sf and bool(win_mask_np[sf:].any()):
                work_items.append((len(win_ids_list), d_idx, sf, win_ids_list, win_mask_np[sf:len(win_ids_list)].copy()))
                n_w += 1
            if hi == n_tok:
                break
            prev = hi
            lo += S

    work_items.sort(key=lambda it: -it[0])
    my_items = work_items[rank::world]
    cached_windows = []
    with torch.no_grad():
        for (_wlen, d_idx, sf, win_ids_list, sel_mask_np) in my_items:
            ids_2d = torch.tensor([win_ids_list], dtype=torch.long, device=device)
            cu_r, _, pos_r, dk_r = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
            cos_r = rope_cos.index_select(0, pos_r)
            sin_r = rope_sin.index_select(0, pos_r)
            ids_1d = ids_2d.reshape(-1)
            log_pos_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
            sink_r = (~dk_r) | (ids_1d == eot_id_h) if eot_id_h >= 0 else (~dk_r)
            h_static = model.hidden(
                ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, len(win_ids_list)),
                log_pos=log_pos_r, sink_local=sink_r,
            )
            w_np, reset_np = M.compute_causal_role_and_reset(win_ids_list, w_helper._role_tbl)
            w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
            sel_mask = torch.from_numpy(sel_mask_np).to(device=device, dtype=torch.bool)
            cached_windows.append((d_idx, sf, ids_1d, sel_mask, h_static, w_tgt, w_np, reset_np))

        for c_idx, c_cfg in enumerate(candidates):
            for (d_idx, sf, ids_1d, sel_mask, h_static, w_tgt, w_np, reset_np) in cached_windows:
                logits = M.dyn_logits_from_h_static(
                    Wh0, h_static, ids_1d, w_tgt, w_np, reset_np, w_helper.head_fisher, c_cfg,
                    bij_lut=w_helper._bij_lut,
                )
                T_w = ids_1d.shape[0]
                nll_bits = F.cross_entropy(logits[sf - 1:T_w - 1], ids_1d[sf:T_w], reduction="none") / ln2
                doc_bits[c_idx, d_idx] += float(nll_bits[sel_mask].double().sum().item())

    del cached_windows
    if use_ddp:
        dist.all_reduce(doc_bits, op=dist.ReduceOp.SUM)
        dist.all_reduce(doc_bytes, op=dist.ReduceOp.SUM)

    valid_d = doc_bytes > 0
    n_valid = int(valid_d.sum().item())
    total_bytes = float(doc_bytes[valid_d].sum().item())
    if n_valid == 0 or total_bytes <= 0:
        return static_cfg, {"status": "zero_arg_bytes", "cal_s": round(time.perf_counter() - t0, 2)}

    cand_bpb = (doc_bits[:, valid_d].sum(dim=1) / total_bytes).cpu().tolist()
    per_doc_bpb = (doc_bits[:, valid_d] / doc_bytes[valid_d].unsqueeze(0)).cpu().numpy()
    base_bpb = cand_bpb[0]

    best_idx = 0
    best_gain = 0.0
    best_win_rate = 0.0
    for c_idx in range(1, n_cand):
        gain = base_bpb - cand_bpb[c_idx]
        wins = float(np.mean(per_doc_bpb[c_idx] < per_doc_bpb[0] - 1e-6))
        if gain >= 0.00015 and wins >= 0.58 and gain > best_gain:
            best_idx = c_idx
            best_gain = gain
            best_win_rate = wins

    if best_idx > 0:
        chosen = dict(candidates[best_idx])
        for k_lr in ("eta_ultra", "eta_fast", "eta_slow", "lr_head"):
            if k_lr in chosen and float(chosen[k_lr]) > 0.0:
                chosen[k_lr] = round(float(chosen[k_lr]) * 0.94, 6)
        wrap_chk = M._M(model, ctok, device, seq_len, dyn_cfg=chosen, head_fisher=head_fisher)
        cau_diff = verify_wrapper_causality(wrap_chk, device, seq_len)
        if not (math.isfinite(cau_diff) and cau_diff <= 1e-4):
            chosen = dict(static_cfg)
            status = f"rejected_causality:{cau_diff:.3e}"
        else:
            status = f"enabled:{chosen.get('name', best_idx)}"
    else:
        chosen = dict(static_cfg)
        cau_diff = 0.0
        status = "kept_static"

    info = {
        "status": status,
        "n_valid_docs": n_valid,
        "base_bpb": round(base_bpb, 6),
        "best_cand_name": str(candidates[best_idx].get("name", best_idx)),
        "best_gain_bpb": round(best_gain, 6),
        "best_win_rate": round(best_win_rate, 3),
        "cand_scores": {str(c.get("name", i)): round(cand_bpb[i], 6) for i, c in enumerate(candidates)},
        "causal_max_diff": float(cau_diff),
        "cal_s": round(time.perf_counter() - t0, 2),
    }
    return chosen, info


def calibrate_rendercopy(
    model,
    ctok,
    head_fisher,
    cal_texts: list,
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    dyn_cfg: dict,
    pointer=None,
):
    """Fits `RenderCopy.Bonus` on top of `(DynEval + SessionPointer)` over unseen-repo `cal_texts`,
    enables `bonus` iff held-out validation gain > 0, and runs full-stack causality verification.
    """
    t0 = time.perf_counter()
    cfg = dict(dyn_cfg) if dyn_cfg else {"enabled": False}
    eos_id = int(model.c["eos_id"])
    wrap = M._M(model, ctok, device, seq_len, dyn_cfg=cfg, head_fisher=head_fisher, pointer=pointer)

    samples = [[], []]
    totals = np.zeros((2, 2), dtype=np.float64)
    bos_w = wrap.bos_id
    L_win = max(2, seq_len - (1 if bos_w is not None else 0))
    step_s = max(1, L_win // 2)
    rc_windows = []
    for d in range(len(cal_texts)):
        txt = cal_texts[d]
        if not txt:
            continue
        ids = ctok.encode(txt)
        if len(ids) < 8:
            continue
        spans = tool_args_spans(txt, tool_call_spans(txt, assistant_spans(txt)))
        s_bytes = span_bytes(txt, spans)
        if s_bytes <= 0:
            continue
        mask = model_output_mask(txt, np.asarray(ctok.token_offsets(txt)), spans)
        part = int(d % 5 == 0)
        if rank == 0:
            totals[part, 1] += s_bytes
        prev = 0
        first_id = int(ids[0])
        n_w = 0
        for lo in range(0, len(ids), step_s):
            if n_w >= 6:
                break
            hi = min(lo + L_win, len(ids))
            prepend = (bos_w is not None) and not (lo == 0 and first_id == bos_w)
            off = 1 if prepend else 0
            y = ([int(bos_w)] + ids[lo:hi]) if prepend else ids[lo:hi]
            m_y = (np.concatenate([[False], mask[lo:hi]])) if prepend else mask[lo:hi]
            sf_y = max(1, prev - lo + off)
            idx = np.nonzero(m_y[1:])[0]
            idx = idx[idx + 1 >= sf_y]
            prev = hi
            if len(idx):
                rc_windows.append((len(y), part, y, idx))
                n_w += 1
            if hi == len(ids):
                break

    rc_windows.sort(key=lambda it: -it[0])
    with torch.no_grad():
        for (_wlen, part, y, idx) in rc_windows[rank::world]:
            y_t = torch.as_tensor(y, dtype=torch.long, device=device)
            logits = wrap.logits(y_t[None])[0]
            p, c, f = R.candidates(y, ctok, eos_id=eos_id)
            sel = np.isin(p, idx)
            p, c, f = p[sel], c[sel], f[sel]
            for i in range(0, len(idx), 256):
                z = torch.as_tensor(idx[i:i + 256], device=device)
                lg = logits.index_select(0, z)
                totals[part, 0] += F.cross_entropy(lg, y_t[z + 1], reduction="sum").item()
            for i in range(0, len(p), 512):
                z = torch.as_tensor(p[i:i + 512], device=device)
                ck = torch.as_tensor(c[i:i + 512], device=device)
                fk = torch.as_tensor(f[i:i + 512], device=device)
                lg = logits.index_select(0, z)
                g, lse, _ = R.enrich(lg, ck, fk)
                tgt = y_t[z + 1, None]
                ll = lg.gather(1, tgt) - lse
                hit = (ck == tgt) & (fk[:, :, 0] != 0)
                samples[part].append((g.cpu(), ll.cpu(), hit.cpu()))
            del logits

    def flatten(rows):
        if not rows:
            return None
        return tuple(torch.cat(v) for v in zip(*rows))

    local = (flatten(samples[0]), flatten(samples[1]), totals)
    if use_ddp:
        allparts = [None] * world
        dist.all_gather_object(allparts, local)
    else:
        allparts = [local]

    rc_info = {"rc_s": 0.0, "enabled": False}
    bonus_sd = None
    if rank == 0:
        train_s = flatten([s[0] for s in allparts if s[0] is not None])
        val_s = flatten([s[1] for s in allparts if s[1] is not None])
        raw = np.sum([s[2] for s in allparts], axis=0)
        if train_s is not None and val_s is not None and len(train_s[0]) > 0 and len(val_s[0]) > 0:
            data = tuple(v.to(device) for v in train_s)
            valid = tuple(v.to(device) for v in val_s)
            net = R.Bonus().to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=0.007)

            def cost(features, ll, hit):
                b = net(features)
                return torch.log1p(torch.exp(b).sum(1)) - torch.log1p((torch.exp((b - ll).clamp(max=50.0)) * hit).sum(1))

            with torch.enable_grad():
                bsz = min(512, len(data[0]))
                for _ in range(400):
                    ind = torch.randint(len(data[0]), (bsz,), device=device)
                    loss = cost(*(v[ind] for v in data)).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                gain = -sum(cost(*(v[i:i + 1024] for v in valid)).sum().item() for i in range(0, len(valid[0]), 1024))
            val_bpb = raw[1, 0] / max(1.0, raw[1, 1]) / math.log(2.0)
            gain_bpb = gain / max(1.0, raw[1, 1]) / math.log(2.0)
            rc_info = {
                "val_docs": sum(i % 5 == 0 for i in range(len(cal_texts))),
                "val_stack_baseline_bpb": round(float(val_bpb), 6),
                "val_gain_bpb": round(float(gain_bpb), 6),
                "fit_positions": int(len(data[0])),
                "val_positions": int(len(valid[0])),
                "rc_s": round(time.perf_counter() - t0, 2),
                "enabled": bool(gain > 0),
            }
            print("[rendercopy]", rc_info, flush=True)
            if gain > 0:
                bonus_sd = {k: v.detach().cpu().tolist() for k, v in net.state_dict().items()}

    if use_ddp:
        bcast = [bonus_sd, rc_info]
        dist.broadcast_object_list(bcast, src=0)
        bonus_sd, rc_info = bcast

    if bonus_sd is not None:
        cfg["bonus"] = bonus_sd

    # Final end-to-end causality & statelessness verification on the complete inference stack
    wrap_final = M._M(model, ctok, device, seq_len, dyn_cfg=cfg, head_fisher=head_fisher, pointer=pointer)
    full_cau = verify_wrapper_causality(wrap_final, device, seq_len)
    rc_info["full_stack_causal_diff"] = float(full_cau)
    if not (math.isfinite(full_cau) and full_cau <= 1e-4):
        if rank == 0:
            print(f"[warn] full-stack causality check {full_cau:.3e} > 1e-4; reverting dynamic/bonus wrappers", flush=True)
        cfg = {"enabled": False}
    return cfg, rc_info
