"""Post-training 8-GPU distributed calibration for:
  1. Streaming KV-Cached Top-K Trunk Causal Dynamic Evaluation + 3TS Conjugate `lm_head` (`calibrate_streaming_ttt`)
  2. Composed Multi-Head 4-View Transduced Canonical Session Pointer (`fit_session_pointer`)
  3. Exact multi-doc causal & stateless verification (`verify_composed_causality`)

All calibration & pointer fitting runs STRICTLY on unseen-repo `--data/train` holdout sessions
(never reading `/data/dev`), inside the timed `train.py` wall clock, with strict held-out safety guards.
"""
import copy
import math
import os
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import model as M
import pointer as PTR
import rendercopy as RC
import streaming_ttt as STTT


def verify_composed_causality(
    model,
    ctok: M.CopyTikTok,
    device: torch.device,
    seq_len: int,
    dyn_cfg: dict,
    head_fisher,
    pointer=None,
    pointer_cfg=None,
    rendercopy=None,
):
    """Exact prefix-perturbation causality & statelessness check with `<eos>`, `<tool_response>`, and `<tool_call>` spans."""
    c_sz = max(64, int(dyn_cfg.get("chunk", 128)))
    T_chk = min(int(seq_len), max(c_sz * 5 + 73, 1536))
    if T_chk < 32:
        return 0.0, 0.0

    w_wrap = M._M(
        model, ctok, device, seq_len,
        dyn_cfg=dyn_cfg, head_fisher=head_fisher,
        pointer=pointer, pointer_cfg=pointer_cfg,
        rendercopy=rendercopy,
    )
    g = torch.Generator().manual_seed(4242)
    V = int(model.c["vocab"])
    x = torch.randint(4, max(8, V - 16), (1, T_chk), generator=g, dtype=torch.long)
    # Inject `<eos>` doc boundary, a closed `<tool_response>` with cat-n gutters, AND `<tool_call>` spans
    if T_chk > 128:
        x[0, T_chk // 5] = int(model.c["eos_id"])
    cut = T_chk // 2 + 17
    tr_toks = ctok.encode('<tool_response>\n  1\tdef foo(x):\n  2\t    return "hi"\n</tool_response>\n')
    tc_toks = ctok.encode('<tool_call>\n{"name": "edit", "arguments": {"old_str": "def foo(x):\\n    return \\"hi\\""}}\n</tool_call>\n')
    ins_tr = (T_chk // 5) + 4
    if tr_toks and tc_toks and ins_tr + len(tr_toks) + len(tc_toks) + 16 < cut:
        x[0, ins_tr : ins_tr + len(tr_toks)] = torch.tensor(tr_toks, dtype=torch.long)
        ins_tc = ins_tr + len(tr_toks) + 2
        x[0, ins_tc : ins_tc + len(tc_toks)] = torch.tensor(tc_toks, dtype=torch.long)
        # Second <tool_call> spanning across `cut` to stress-test causal mask inside pointer & rendercopy!
        tc_open = w_wrap.tokenize("<tool_call>")
        p2 = max(ins_tc + len(tc_toks) + 2, cut - 12)
        for k, tid in enumerate(tc_open):
            if p2 + k < cut:
                x[0, p2 + k] = int(tid)
    else:
        tc_open = w_wrap.tokenize("<tool_call>")
        tc_close = w_wrap.tokenize("</tool_call>")
        if tc_open and tc_close and cut > len(tc_open) + len(tc_close) + 40:
            p0 = T_chk // 3
            for k, tid in enumerate(tc_open):
                if p0 + k < cut - 20:
                    x[0, p0 + k] = int(tid)
            p1 = min(cut - len(tc_close) - 5, p0 + 28)
            for k, tid in enumerate(tc_close):
                if p1 + k < cut:
                    x[0, p1 + k] = int(tid)
            p2 = max(p1 + len(tc_close) + 2, cut - 12)
            for k, tid in enumerate(tc_open):
                if p2 + k < cut:
                    x[0, p2 + k] = int(tid)

    y = x.clone()
    y[:, cut:] = torch.randint(4, max(8, V - 16), (1, T_chk - cut), generator=g, dtype=torch.long)

    lx1 = w_wrap.logits(x)
    ly = w_wrap.logits(y)
    lx2 = w_wrap.logits(x)
    causal_diff = float((lx1[:, :cut] - ly[:, :cut]).abs().max().item())
    stateless_diff = float((lx1 - lx2).abs().max().item())
    return causal_diff, stateless_diff


def _prepare_eval_windows(
    w_helper: M._M,
    texts: list,
    seq_len: int,
    min_doc_toks: int,
    rank: int,
    world: int,
    smoke_mode: bool,
    use_ddp: bool = False,
):
    """Tokenize & locate `tool_args` spans with window-level snake load-balancing across DDP ranks.

    Prevents the doc-level rank imbalance straggler stall (one rank holding a multi-window 200K-token
    session while other ranks finish early and wait at `all_reduce`).
    """
    from nanotb.score import assistant_spans, model_output_mask, span_bytes, tool_args_spans, tool_call_spans

    n_docs = len(texts)
    my_docs = list(range(rank, n_docs, world))
    doc_bytes_local = np.zeros(n_docs, dtype=np.float64)
    tok_cache = {}
    local_meta = []

    def _tok_doc(d_idx: int):
        if d_idx in tok_cache:
            return tok_cache[d_idx]
        text = texts[d_idx]
        if not text:
            tok_cache[d_idx] = None
            return None
        if smoke_mode and len(text) > max(48000, seq_len * 24):
            text = text[: max(48000, seq_len * 24)]
        ids_list = w_helper.tokenize(text)
        if len(ids_list) <= min_doc_toks:
            tok_cache[d_idx] = None
            return None
        offs_list = w_helper.token_offsets(text)
        asst_sp = assistant_spans(text)
        tc_sp = tool_call_spans(text, asst_sp)
        a_spans = tool_args_spans(text, tc_sp)
        a_bytes = span_bytes(text, a_spans)
        if a_bytes <= 0 or not offs_list:
            tok_cache[d_idx] = None
            return None
        offs_np = np.asarray(offs_list, dtype=np.int64)
        a_mask = model_output_mask(text, offs_np, a_spans)
        res = (ids_list, a_mask, float(a_bytes))
        tok_cache[d_idx] = res
        return res

    S = max(1, seq_len // 2)
    for d_idx in my_docs:
        parsed = _tok_doc(d_idx)
        if parsed is None:
            continue
        ids_list, a_mask, a_bytes = parsed
        doc_bytes_local[d_idx] = a_bytes
        lo, prev = 0, 0
        n_tok = len(ids_list)
        while lo < n_tok:
            hi = min(lo + seq_len, n_tok)
            sf = max(1, prev - lo)
            if (hi - lo) > sf and bool(a_mask[lo + sf : hi].any()):
                local_meta.append((d_idx, lo, hi, sf, hi - lo))
            if hi == n_tok:
                break
            prev = hi
            lo += S

    if use_ddp and world > 1:
        gathered = [None] * world
        dist.all_gather_object(gathered, local_meta)
        all_meta = [item for sub in gathered for item in sub]
        # Longest-Processing-Time snake assignment balances total tokens & window count across ranks
        all_meta.sort(key=lambda x: (-x[4], x[0], x[1]))
        assigned = []
        period = 2 * world
        for idx, item in enumerate(all_meta):
            slot = idx % period
            owner = slot if slot < world else (period - 1 - slot)
            if owner == rank:
                assigned.append(item)
    else:
        assigned = local_meta

    windows = []
    for (d_idx, lo, hi, sf, _wlen) in assigned:
        parsed = _tok_doc(d_idx)
        if parsed is None:
            continue
        ids_list, a_mask, _ = parsed
        windows.append((d_idx, sf, ids_list[lo:hi], a_mask[lo:hi]))
    return windows, doc_bytes_local


def calibrate_streaming_ttt(
    model,
    ctok: M.CopyTikTok,
    head_fisher: torch.Tensor,
    val_texts: list,
    seq_len: int,
    dyn_chunk: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    enable_trunk: bool = True,
    smoke_mode: bool = False,
):
    """2-Phase 8-GPU Distributed Calibration:
      Phase A (~2s): Static + 3TS Conjugate `lm_head` sweep (cached `h_static`, 0 trunk recompute).
      Phase B (~12-16s): Streaming KV-Cached Top-K Trunk Causal TTT sweep around Krause-scale `lr_trunk`
        (`2e-4 .. 1.5e-3`), strictly gated on unseen-repo `tool_args` BPB + win-rate + causality.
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
        "lr_trunk": 0.0,
    }
    n_docs = len(val_texts)
    if n_docs == 0:
        return static_cfg, {"status": "no_val_docs", "cal_s": 0.0}

    head_cands = [
        static_cfg,
        # Clean 2TS spherical head (no eta_ultra, no gamma_conj; fast chunk=256/512 for 2-member ensemble scoring)
        {"name": "2ts_256_conserv", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "eta_ultra": 0.0, "eta_fast": 0.22, "eta_slow": 0.08, "dec_ultra": 0.0, "dec_fast": 0.08, "dec_slow": 0.008, "max_rel_tan": 0.28, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0, "lr_trunk": 0.0},
        {"name": "2ts_256_bal", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "eta_ultra": 0.0, "eta_fast": 0.36, "eta_slow": 0.14, "dec_ultra": 0.0, "dec_fast": 0.12, "dec_slow": 0.010, "max_rel_tan": 0.30, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0, "lr_trunk": 0.0},
        {"name": "2ts_512_conserv", "enabled": True, "head_mode": "sph_multits", "chunk": 512, "eta_ultra": 0.0, "eta_fast": 0.28, "eta_slow": 0.10, "dec_ultra": 0.0, "dec_fast": 0.12, "dec_slow": 0.010, "max_rel_tan": 0.30, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0, "lr_trunk": 0.0},
        {"name": "2ts_512_bal", "enabled": True, "head_mode": "sph_multits", "chunk": 512, "eta_ultra": 0.0, "eta_fast": 0.44, "eta_slow": 0.18, "dec_ultra": 0.0, "dec_fast": 0.16, "dec_slow": 0.014, "max_rel_tan": 0.32, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0, "lr_trunk": 0.0},
        # 3TS spherical conjugate head (ultra + fast + slow + bijective escape-conjugate coupling)
        {"name": "3ts_256_bal_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "eta_ultra": 0.22, "eta_fast": 0.32, "eta_slow": 0.13, "dec_ultra": 0.42, "dec_fast": 0.12, "dec_slow": 0.010, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0, "lr_trunk": 0.0},
        {"name": "3ts_512_bal_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 512, "eta_ultra": 0.26, "eta_fast": 0.38, "eta_slow": 0.16, "dec_ultra": 0.50, "dec_fast": 0.16, "dec_slow": 0.014, "max_rel_tan": 0.32, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0, "lr_trunk": 0.0},
    ]
    if smoke_mode:
        head_cands = [head_cands[0], head_cands[2]]

    w_helper = M._M(model, ctok, device, seq_len, dyn_cfg=static_cfg, head_fisher=head_fisher)
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = M.rope_tables(seq_len, r_dim, model.c["rope_theta"], device)
    eos_id = int(model.c["eos_id"])
    eot_id_h = int(w_helper.eot_id)
    ln2 = math.log(2.0)
    Wh0 = model.lm_head.weight.detach().float()
    min_doc_toks = max(64, int(dyn_chunk))

    windows, doc_bytes_local = _prepare_eval_windows(
        w_helper, val_texts, seq_len, min_doc_toks, rank, world, smoke_mode, use_ddp=use_ddp
    )
    doc_bytes = torch.from_numpy(doc_bytes_local).to(device=device, dtype=torch.float64)
    if use_ddp:
        dist.all_reduce(doc_bytes, op=dist.ReduceOp.SUM)
    valid_d = doc_bytes > 0
    n_valid = int(valid_d.sum().item())
    total_bytes = float(doc_bytes[valid_d].sum().item())
    if n_valid == 0 or total_bytes <= 0.0:
        return static_cfg, {"status": "zero_arg_bytes", "cal_s": round(time.perf_counter() - t0, 2)}

    # --- Phase A: Head-only 3TS sweep (cached h_static) ---
    n_head = len(head_cands)
    head_bits = torch.zeros((n_head, n_docs), dtype=torch.float64, device=device)
    cached_a = []
    with torch.no_grad():
        for (d_idx, sf, win_ids_list, win_mask_np) in windows:
            ids_2d = torch.tensor([win_ids_list], dtype=torch.long, device=device)
            cu_r, _, pos_r, dk_r = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
            cos_r = rope_cos.index_select(0, pos_r)
            sin_r = rope_sin.index_select(0, pos_r)
            ids_1d = ids_2d.reshape(-1)
            if w_helper._layout_lut is not None:
                cos_r, sin_r = M.apply_layout_rotary(ids_1d, dk_r, w_helper._layout_lut, cos_r, sin_r)
            lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
            sl_r = (~dk_r) | (ids_1d == eot_id_h) if eot_id_h >= 0 else (~dk_r)
            h_static = model.hidden(
                ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, len(win_ids_list)),
                log_pos=lp_r, sink_local=sl_r,
            )
            w_np, reset_np = M.compute_causal_role_and_reset(win_ids_list, w_helper._role_tbl)
            w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
            sel_mask = torch.from_numpy(win_mask_np[sf:len(win_ids_list)]).to(device=device, dtype=torch.bool)
            cached_a.append((d_idx, sf, ids_1d, cos_r, sin_r, dk_r, lp_r, ~dk_r, sl_r, sel_mask, h_static, w_tgt, w_np, reset_np))

        head_timings = {}
        for c_idx, c_cfg in enumerate(head_cands):
            ht0 = time.perf_counter()
            for (d_idx, sf, ids_1d, _c, _s, _dk, _lp, _sg, _sl, sel_mask, h_static, w_tgt, w_np, reset_np) in cached_a:
                logits = M.dyn_logits_from_h_static(
                    Wh0, h_static, ids_1d, w_tgt, w_np, reset_np, head_fisher, c_cfg,
                    bij_lut=w_helper._bij_lut,
                )
                T_w = ids_1d.shape[0]
                nll_bits = F.cross_entropy(logits[sf - 1:T_w - 1], ids_1d[sf:T_w], reduction="none") / ln2
                head_bits[c_idx, d_idx] += float(nll_bits[sel_mask].double().sum().item())
            if device.type == "cuda":
                torch.cuda.synchronize()
            head_timings[str(c_cfg["name"])] = round(
                (time.perf_counter() - ht0) / max(1, len(cached_a)) * 1000.0, 1
            )

    if use_ddp:
        dist.all_reduce(head_bits, op=dist.ReduceOp.SUM)

    head_bpb = (head_bits[:, valid_d].sum(dim=1) / total_bytes).cpu().tolist()
    head_per_doc = (head_bits[:, valid_d] / doc_bytes[valid_d].unsqueeze(0)).cpu().numpy()
    base_bpb = head_bpb[0]

    best_head_idx = 0
    best_head_gain = 0.0
    best_head_wr = 0.0
    for c_idx in range(1, n_head):
        g = base_bpb - head_bpb[c_idx]
        wr = float(np.mean(head_per_doc[c_idx] < head_per_doc[0] - 1e-6))
        if g >= 0.00018 and wr >= 0.55 and g > best_head_gain:
            best_head_idx = c_idx
            best_head_gain = g
            best_head_wr = wr

    cand_scores = {str(c["name"]): round(head_bpb[i], 6) for i, c in enumerate(head_cands)}
    best_cfg = dict(head_cands[best_head_idx])
    best_bpb = head_bpb[best_head_idx]
    best_per_doc = head_per_doc[best_head_idx]
    best_win_rate = best_head_wr

    # Free `h_static` before Phase B trunk autograd!
    slim_windows = [
        (d_idx, sf, ids_1d, cos_r, sin_r, dk_r, lp_r, sg_r, sl_r, sel_mask, w_tgt, w_np, reset_np)
        for (d_idx, sf, ids_1d, cos_r, sin_r, dk_r, lp_r, sg_r, sl_r, sel_mask, _hs, w_tgt, w_np, reset_np) in cached_a
    ]
    del cached_a
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # --- Phase B: Streaming KV-Cached Top-K Trunk TTT sweep ---
    trunk_timings = {}
    if enable_trunk and len(model.layers) >= 2:
        has_moe = any(getattr(blk, "has_moe", False) for blk in model.layers)
        ref_h = head_cands[best_head_idx] if best_head_idx > 0 else head_cands[min(2, n_head - 1)]
        # Token-matched decay rates for chunk=512 (4x chunk=128 -> ~2x per-chunk decay)
        c_trk = 512 if not smoke_mode else max(64, int(dyn_chunk))
        base_trk_head = {
            "enabled": True,
            "head_mode": "sph_multits",
            "chunk": c_trk,
            "eta_ultra": float(ref_h.get("eta_ultra", 0.26)),
            "eta_fast": float(ref_h.get("eta_fast", 0.34)),
            "eta_slow": float(ref_h.get("eta_slow", 0.14)),
            "dec_ultra": 0.45,
            "dec_fast": 0.14,
            "dec_slow": 0.012,
            "max_rel_tan": float(ref_h.get("max_rel_tan", 0.30)),
            "gamma_conj": float(ref_h.get("gamma_conj", 0.14)),
            "gamma_neg": float(ref_h.get("gamma_neg", 1.0)),
            "r0_pow": float(ref_h.get("r0_pow", 1.0)),
            "gn_floor_trunk": 0.05,
        }
        # Fast zero-KV-staleness last-MLP SwiGLU + 3TS spherical head TTT only
        # (Multi-layer KV-cached autograd trunk TTT is 10-20x slower on H100 and loses to fast 3TS+last_mlp)
        c_256 = 256 if not smoke_mode else max(64, int(dyn_chunk))
        trunk_cands = [
            {**base_trk_head, "name": "ttt_last_mlp_c256_lr15e5", "chunk": c_256, "dec_ultra": 0.36, "dec_fast": 0.10, "dec_slow": 0.008, "only_last_mlp": True, "k_adapt_layers": 1, "lr_trunk": 1.5e-4, "decay_trunk": 0.02, "freeze_kv": True, "adapt_moe_experts": False},
            {**base_trk_head, "name": "ttt_last_mlp_c256_lr3e4", "chunk": c_256, "dec_ultra": 0.36, "dec_fast": 0.10, "dec_slow": 0.008, "only_last_mlp": True, "k_adapt_layers": 1, "lr_trunk": 3.0e-4, "decay_trunk": 0.02, "freeze_kv": True, "adapt_moe_experts": False},
            {**base_trk_head, "name": "ttt_last_mlp_c256_lr6e4", "chunk": c_256, "dec_ultra": 0.36, "dec_fast": 0.10, "dec_slow": 0.008, "only_last_mlp": True, "k_adapt_layers": 1, "lr_trunk": 6.0e-4, "decay_trunk": 0.03, "freeze_kv": True, "adapt_moe_experts": False},
            {**base_trk_head, "name": "ttt_last_mlp_c256_lr12e4", "chunk": c_256, "dec_ultra": 0.36, "dec_fast": 0.10, "dec_slow": 0.008, "only_last_mlp": True, "k_adapt_layers": 1, "lr_trunk": 1.2e-3, "decay_trunk": 0.03, "freeze_kv": True, "adapt_moe_experts": False},
            {**base_trk_head, "name": "ttt_last_mlp_c512_lr15e5", "chunk": c_trk, "only_last_mlp": True, "k_adapt_layers": 1, "lr_trunk": 1.5e-4, "decay_trunk": 0.03, "freeze_kv": True, "adapt_moe_experts": False},
            {**base_trk_head, "name": "ttt_last_mlp_c512_lr3e4", "chunk": c_trk, "only_last_mlp": True, "k_adapt_layers": 1, "lr_trunk": 3.0e-4, "decay_trunk": 0.03, "freeze_kv": True, "adapt_moe_experts": False},
            {**base_trk_head, "name": "ttt_last_mlp_c512_lr6e4", "chunk": c_trk, "only_last_mlp": True, "k_adapt_layers": 1, "lr_trunk": 6.0e-4, "decay_trunk": 0.04, "freeze_kv": True, "adapt_moe_experts": False},
            {**base_trk_head, "name": "ttt_last_mlp_c512_lr12e4", "chunk": c_trk, "only_last_mlp": True, "k_adapt_layers": 1, "lr_trunk": 1.2e-3, "decay_trunk": 0.04, "freeze_kv": True, "adapt_moe_experts": False},
            {**base_trk_head, "name": "ttt_last_mlp_c512_lr25e4", "chunk": c_trk, "only_last_mlp": True, "k_adapt_layers": 1, "lr_trunk": 2.5e-3, "decay_trunk": 0.05, "freeze_kv": True, "adapt_moe_experts": False},
        ]
        if has_moe:
            trunk_cands.append(
                {**base_trk_head, "name": "ttt_last_mlp_exp_c256_lr6e4", "chunk": c_256, "dec_ultra": 0.36, "dec_fast": 0.10, "dec_slow": 0.008, "only_last_mlp": True, "k_adapt_layers": 1, "lr_trunk": 6.0e-4, "decay_trunk": 0.03, "freeze_kv": True, "adapt_moe_experts": True}
            )
        if smoke_mode:
            trunk_cands = [trunk_cands[1], trunk_cands[3]]

        n_trk = len(trunk_cands)
        trk_bits = torch.zeros((n_trk, n_docs), dtype=torch.float64, device=device)
        for ti, t_cfg in enumerate(trunk_cands):
            tt0 = time.perf_counter()
            for (d_idx, sf, ids_1d, cos_r, sin_r, dk_r, lp_r, sg_r, sl_r, sel_mask, w_tgt, w_np, reset_np) in slim_windows:
                logits = STTT.streaming_ttt_logits(
                    model, ids_1d, cos_r, sin_r, dk_r, lp_r, sg_r, sl_r,
                    w_tgt, w_np, reset_np, head_fisher, w_helper._bij_lut,
                    t_cfg, M, return_hidden=False,
                )
                T_w = ids_1d.shape[0]
                with torch.no_grad():
                    nll_bits = F.cross_entropy(logits[sf - 1:T_w - 1], ids_1d[sf:T_w], reduction="none") / ln2
                    trk_bits[ti, d_idx] += float(nll_bits[sel_mask].double().sum().item())
            if device.type == "cuda":
                torch.cuda.synchronize()
            trunk_timings[str(t_cfg["name"])] = round(
                (time.perf_counter() - tt0) / max(1, len(slim_windows)) * 1000.0, 1
            )

        if use_ddp:
            dist.all_reduce(trk_bits, op=dist.ReduceOp.SUM)

        trk_bpb = (trk_bits[:, valid_d].sum(dim=1) / total_bytes).cpu().tolist()
        trk_per_doc = (trk_bits[:, valid_d] / doc_bytes[valid_d].unsqueeze(0)).cpu().numpy()
        for ti, t_cfg in enumerate(trunk_cands):
            cand_scores[str(t_cfg["name"])] = round(trk_bpb[ti], 6)

        # Require >= 0.00025 BPB improvement over best Phase A (head-only/static), >= 55% win-rate, and fast eval!
        if use_ddp and world > 1:
            t_list = [trunk_timings]
            dist.broadcast_object_list(t_list, src=0)
            trunk_timings = t_list[0]
        ref_bpb = best_bpb
        ref_pd = best_per_doc
        max_ms_win = 900.0 if (device.type == "cuda" and not smoke_mode) else 1e9
        for ti, t_cfg in enumerate(trunk_cands):
            gain_over_ref = ref_bpb - trk_bpb[ti]
            wr_over_ref = float(np.mean(trk_per_doc[ti] < ref_pd - 1e-6))
            ms_w = float(trunk_timings.get(str(t_cfg["name"]), 0.0))
            if gain_over_ref >= 0.00025 and wr_over_ref >= 0.55 and ms_w <= max_ms_win and trk_bpb[ti] < best_bpb:
                best_cfg = dict(t_cfg)
                best_bpb = trk_bpb[ti]
                best_win_rate = float(np.mean(trk_per_doc[ti] < head_per_doc[0] - 1e-6))

    del slim_windows
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Apply conservative 0.94 shrinkage & strict causality/statelessness verification
    # (If Phase B trunk TTT ever trips safety, fall back to verified Phase A head-only TTT before static!)
    def _shrink_and_verify(cfg_in: dict):
        c_out = dict(cfg_in)
        shrink = 0.94
        for k_lr in ("eta_ultra", "eta_fast", "eta_slow", "lr_head", "lr_trunk"):
            if k_lr in c_out and float(c_out[k_lr]) > 0.0:
                c_out[k_lr] = round(float(c_out[k_lr]) * shrink, 7)
        if rank == 0:
            cd, sd = verify_composed_causality(model, ctok, device, seq_len, c_out, head_fisher)
            pair = [float(cd), float(sd)]
        else:
            pair = [0.0, 0.0]
        if use_ddp and world > 1:
            dist.broadcast_object_list(pair, src=0)
        return c_out, float(pair[0]), float(pair[1])

    if bool(best_cfg.get("enabled", False)):
        chosen, cau_diff, st_diff = _shrink_and_verify(best_cfg)
        if not (math.isfinite(cau_diff) and cau_diff <= 1e-4 and math.isfinite(st_diff) and st_diff <= 1e-5):
            if float(best_cfg.get("lr_trunk", 0.0)) > 0.0 and best_head_idx > 0:
                chosen_fb, cd_fb, sd_fb = _shrink_and_verify(head_cands[best_head_idx])
                if math.isfinite(cd_fb) and cd_fb <= 1e-4 and math.isfinite(sd_fb) and sd_fb <= 1e-5:
                    chosen, cau_diff, st_diff = chosen_fb, cd_fb, sd_fb
                    status = f"fallback_head:{chosen.get('name', '2ts')}"
                else:
                    chosen = static_cfg
                    status = f"rejected_safety:cau={cau_diff:.2e},st={st_diff:.2e}"
            else:
                chosen = static_cfg
                status = f"rejected_safety:cau={cau_diff:.2e},st={st_diff:.2e}"
        else:
            status = f"enabled:{chosen.get('name', 'ttt')}"
    else:
        chosen = static_cfg
        cau_diff, st_diff = 0.0, 0.0
        status = "kept_static"

    info = {
        "status": status,
        "n_valid_docs": n_valid,
        "total_arg_bytes": int(round(total_bytes)),
        "base_bpb": round(base_bpb, 6),
        "best_head_name": str(head_cands[best_head_idx]["name"]),
        "best_head_bpb": round(head_bpb[best_head_idx], 6),
        "chosen_name": str(chosen.get("name", "static")),
        "chosen_val_bpb": round(best_bpb, 6),
        "best_gain_bpb": round(base_bpb - best_bpb, 6),
        "best_win_rate": round(best_win_rate, 3),
        "cand_scores": cand_scores,
        "head_ms_per_win": head_timings,
        "trunk_ms_per_win": trunk_timings,
        "causal_max_diff": float(cau_diff),
        "stateless_max_diff": float(st_diff),
        "cal_s": round(time.perf_counter() - t0, 2),
    }
    return chosen, info


def _fit_rendercopy_on_items(
    fit_items: list,
    val_items: list,
    tot_val_bytes: float,
    ctok: M.CopyTikTok,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    ptr=None,
    q_chunk: int = 512,
    role_tbl: dict = None,
    smoke_mode: bool = False,
):
    """Fit 640-param strictly causal `RenderCopyBonus` on post-pointer cached windows using exact full-vocab NLL."""
    t0 = time.perf_counter()
    disabled_cfg = {"enabled": False, "q_chunk": int(q_chunk)}
    ln2 = math.log(2.0)

    def _collect(items: list, is_val: bool):
        f_list, ylp_list, hit_list, w_list = [], [], [], []
        for it in items:
            ids_i, h_i, lm_i, pos_i, dk_i, tgt_i, is_a, w_f, _mb = it
            ids_list = ids_i.tolist()
            rc_pos, rc_cands, rc_feats = RC.candidates(
                ids_list, ctok, eos_id=ctok.eos_id, bos_id=ctok.bos_id, role_tbl=role_tbl
            )
            if len(rc_pos) == 0:
                continue
            pos_list = pos_i.tolist()
            pos_map = {int(p): idx for idx, p in enumerate(pos_list)}
            keep_rc, keep_row = [], []
            for r_i, p_rc in enumerate(rc_pos):
                row_idx = pos_map.get(int(p_rc))
                if row_idx is not None:
                    keep_rc.append(r_i)
                    keep_row.append(row_idx)
            if not keep_rc:
                continue

            if ids_i.device != device:
                ids_d = ids_i.to(device)
                h_d = h_i.to(device)
                lm_d = lm_i.to(device)
                pos_d = pos_i.to(device)
                dk_d = dk_i.to(device)
                tgt_d = tgt_i.to(device)
                is_a_d = is_a.to(device)
                w_f_d = w_f.to(device)
            else:
                ids_d, h_d, lm_d, pos_d, dk_d, tgt_d, is_a_d, w_f_d = (
                    ids_i, h_i, lm_i, pos_i, dk_i, tgt_i, is_a, w_f
                )

            with torch.no_grad():
                if ptr is not None:
                    ptr.eval()
                    st = ptr.prepare(ids_d, h_d, doc_keep=dk_d)
                    post_logits = ptr(ids_d, h_d, pos_d, lm_d, st, target=None, q_chunk=q_chunk)
                else:
                    post_logits = lm_d

                row_t = torch.tensor(keep_row, dtype=torch.long, device=device)
                rc_idx_np = np.asarray(keep_rc, dtype=np.int64)
                if is_val:
                    sub_mask = is_a_d.index_select(0, row_t)
                    if not sub_mask.any():
                        continue
                    sub_m_cpu = sub_mask.cpu().numpy()
                    row_t = row_t[sub_mask]
                    rc_idx_np = rc_idx_np[sub_m_cpu]
                    w_sel = torch.ones(row_t.shape[0], dtype=torch.float32, device=device)
                else:
                    w_sel = w_f_d.index_select(0, row_t)
                    sub_mask = w_sel > 0.0
                    if not sub_mask.any():
                        continue
                    sub_m_cpu = sub_mask.cpu().numpy()
                    row_t = row_t[sub_mask]
                    rc_idx_np = rc_idx_np[sub_m_cpu]
                    w_sel = w_sel[sub_mask]

                c_t = torch.as_tensor(rc_cands[rc_idx_np], dtype=torch.long, device=device)
                f_t = torch.as_tensor(rc_feats[rc_idx_np], dtype=torch.float32, device=device)
                rows = post_logits.index_select(0, row_t)
                y_sel = tgt_d.index_select(0, row_t)
                f_en, lse, _lp = RC.enrich(rows, c_t, f_t)
                y_lp = rows.float().gather(1, y_sel[:, None]).squeeze(1) - lse.squeeze(1)
                valid_c = f_t[:, :, 0] != 0.0
                hit_m = valid_c & (c_t == y_sel[:, None])
                f_list.append(f_en)
                ylp_list.append(y_lp)
                hit_list.append(hit_m)
                w_list.append(w_sel)
                del post_logits, rows

        if not f_list:
            return None, None, None, None
        return (
            torch.cat(f_list, dim=0),
            torch.cat(ylp_list, dim=0),
            torch.cat(hit_list, dim=0),
            torch.cat(w_list, dim=0),
        )

    f_fit, ylp_fit, hit_fit, w_fit = _collect(fit_items, is_val=False)
    f_val, ylp_val, hit_val, _ = _collect(val_items, is_val=True)

    n_fit_loc = 0 if f_fit is None else int(f_fit.shape[0])
    n_val_loc = 0 if f_val is None else int(f_val.shape[0])
    counts_t = torch.tensor([n_fit_loc, n_val_loc], dtype=torch.long, device=device)
    if use_ddp:
        dist.all_reduce(counts_t, op=dist.ReduceOp.SUM)
    n_fit_tot, n_val_tot = int(counts_t[0].item()), int(counts_t[1].item())
    if n_fit_tot == 0 or n_val_tot == 0 or tot_val_bytes <= 0.0:
        return None, disabled_cfg, {
            "status": "no_candidates",
            "n_fit_rows": n_fit_tot,
            "n_val_rows": n_val_tot,
            "fit_s": round(time.perf_counter() - t0, 2),
        }

    torch.manual_seed(4545)
    rc = RC.RenderCopyBonus().to(device)
    if use_ddp and world > 1:
        for p in rc.parameters():
            dist.broadcast(p.data, src=0)

    def _exact_rc_nll(f_en: torch.Tensor, y_lp: torch.Tensor, hit_m: torch.Tensor):
        b = rc(f_en)  # [Q, K], masked invalid slots to -80.0
        lse_b = torch.logsumexp(b, dim=-1)
        log_z_ratio = torch.logaddexp(torch.zeros_like(lse_b), lse_b)
        has_hit = hit_m.any(dim=-1)
        b_hit = (b * hit_m.float()).sum(dim=-1)
        new_lp = torch.where(has_hit, torch.logaddexp(y_lp, b_hit), y_lp) - log_z_ratio
        return -new_lp

    def _eval_val_gain_bpb():
        rc.eval()
        delta_bits = torch.zeros((), dtype=torch.float64, device=device)
        with torch.no_grad():
            if f_val is not None and f_val.shape[0] > 0:
                nll_new = _exact_rc_nll(f_val, ylp_val, hit_val)
                nll_base = -ylp_val
                delta_bits = ((nll_base - nll_new).double().sum()) / ln2
        if use_ddp:
            dist.all_reduce(delta_bits, op=dist.ReduceOp.SUM)
        return float(delta_bits.item()) / tot_val_bytes

    init_gain = _eval_val_gain_bpb()
    best_gain = 0.0
    best_sd = None
    best_step = 0
    if init_gain > best_gain:
        best_gain = init_gain
        best_sd = {k: v.detach().cpu().clone() for k, v in rc.state_dict().items()}

    n_steps = 40 if smoke_mode else 240
    lr0 = 5e-3
    opt_rc = torch.optim.AdamW(rc.parameters(), lr=lr0, weight_decay=1e-3)
    eval_every = max(8, n_steps // 10)
    w_fit_sum = float(w_fit.sum().item()) if w_fit is not None else 0.0
    w_sum_t = torch.tensor(w_fit_sum, dtype=torch.float64, device=device)
    if use_ddp:
        dist.all_reduce(w_sum_t, op=dist.ReduceOp.SUM)
    glob_w_sum = max(1e-6, float(w_sum_t.item()))

    for stp in range(1, n_steps + 1):
        rc.train()
        prog = float(stp - 1) / float(max(1, n_steps - 1))
        lr_now = lr0 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for grp in opt_rc.param_groups:
            grp["lr"] = lr_now
        opt_rc.zero_grad(set_to_none=True)
        if f_fit is not None and w_fit_sum > 0.0:
            nll_f = _exact_rc_nll(f_fit, ylp_fit, hit_fit)
            loss = (nll_f * w_fit).sum() / glob_w_sum
            loss.backward()
        else:
            for p in rc.parameters():
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
        if use_ddp and world > 1:
            for p in rc.parameters():
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        torch.nn.utils.clip_grad_norm_(rc.parameters(), 1.0)
        opt_rc.step()

        if stp % eval_every == 0 or stp == n_steps:
            g_bpb = _eval_val_gain_bpb()
            if g_bpb > best_gain:
                best_gain = g_bpb
                best_step = stp
                best_sd = {k: v.detach().cpu().clone() for k, v in rc.state_dict().items()}

    min_gain = 0.00005 if smoke_mode else 0.00015
    if best_sd is not None and best_gain >= min_gain:
        rc.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
        rc.eval()
        ret_rc = rc
        rc_cfg = {"enabled": True, "q_chunk": int(q_chunk)}
        status = f"enabled:step={best_step}"
    else:
        ret_rc = None
        rc_cfg = disabled_cfg
        status = f"rejected_gain:{best_gain:.6f}"

    info = {
        "status": status,
        "init_gain_bpb": round(init_gain, 6),
        "val_gain_bpb": round(best_gain, 6),
        "best_step": int(best_step),
        "n_fit_rows": n_fit_tot,
        "n_val_rows": n_val_tot,
        "fit_s": round(time.perf_counter() - t0, 2),
    }
    return ret_rc, rc_cfg, info


def fit_session_pointer(
    model,
    ctok: M.CopyTikTok,
    head_fisher: torch.Tensor,
    dyn_cfg: dict,
    fit_texts: list,
    val_texts: list,
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    n_heads: int = 2,
    d_head: int = 64,
    steps: int = 120,
    lr: float = 3e-3,
    q_chunk: int = 512,
    use_rendercopy: bool = True,
    smoke_mode: bool = False,
):
    """Fit `MultiHeadSessionPointer` (and optional `RenderCopyBonus`) strictly on unseen-repo `fit_texts`,
    validated and strictly gated on disjoint unseen-repo `val_texts`.
    """
    t0 = time.perf_counter()
    disabled_cfg = {"enabled": False, "n_heads": int(n_heads), "d_head": int(d_head), "q_chunk": int(q_chunk)}
    disabled_rc_cfg = {"enabled": False, "q_chunk": int(q_chunk)}
    if not fit_texts or not val_texts:
        return None, disabled_cfg, None, disabled_rc_cfg, {"status": "no_texts", "fit_s": 0.0}

    V = int(model.c["vocab"])
    D = int(model.c["hidden"])
    ln2 = math.log(2.0)
    tok_bytes_lut = torch.from_numpy(ctok.pb_lens.astype(np.float32)).to(device=device)

    w_helper = M._M(model, ctok, device, seq_len, dyn_cfg=dyn_cfg, head_fisher=head_fisher)

    def _extract_windows(texts: list, max_gpu_bytes: int):
        raw_wins, doc_bytes_loc = _prepare_eval_windows(
            w_helper, texts, seq_len, min_doc_toks=64, rank=rank, world=world, smoke_mode=smoke_mode, use_ddp=use_ddp
        )
        items = []
        extra_miss_bits = 0.0
        used_gpu = 0
        for (d_idx, sf, win_ids_list, win_mask_np) in raw_wins:
            T_w = len(win_ids_list)
            ids_1d = torch.tensor(win_ids_list, dtype=torch.long, device=device)
            p_call_all = PTR.causal_tool_call_positions_from_role_tbl(win_ids_list, w_helper._role_tbl, device)
            # Restrict to positions predicting targets in `[sf, T_w - 1]` (i.e. `pos in [sf - 1, T_w - 2]`)
            valid_p = (p_call_all >= (sf - 1)) & (p_call_all < (T_w - 1))
            p_call = p_call_all[valid_p]
            args_mask_t = torch.from_numpy(win_mask_np).to(device=device, dtype=torch.bool)
            sel_mask = args_mask_t[sf:T_w]
            pos_args_all = torch.nonzero(sel_mask, as_tuple=False).reshape(-1) + (sf - 1)
            if p_call.numel() == 0:
                if pos_args_all.numel() > 0:
                    out_s1, _, _ = w_helper.stage1_forward_row(ids_1d, win_ids_list, return_hidden=False)
                    with torch.no_grad():
                        extra_miss_bits += float(
                            (F.cross_entropy(out_s1[pos_args_all], ids_1d[pos_args_all + 1], reduction="sum") / ln2).item()
                        )
                    del out_s1
                continue
            out_s1, h_s1, dk_r = w_helper.stage1_forward_row(ids_1d, win_ids_list, return_hidden=True)
            with torch.no_grad():
                tgt_call = ids_1d[p_call + 1]
                # Exact `tool_args` mask at `p_call + 1`
                is_args = args_mask_t[p_call + 1]
                # Exact BPB-aligned weights: 1.0 on tool_args (exact BPB numerator!), 0.20 on non-args tool_call tokens
                w_fit = torch.where(is_args, torch.ones(tgt_call.shape, dtype=torch.float32, device=device), torch.full(tgt_call.shape, 0.20, dtype=torch.float32, device=device))
                # Base NLL on tool_args positions NOT covered by `<tool_call>` (tracked for exact BPB!)
                in_call_set = torch.zeros(T_w, dtype=torch.bool, device=device)
                in_call_set[p_call] = True
                miss_args = pos_args_all[~in_call_set[pos_args_all]]
                if miss_args.numel() > 0:
                    miss_bits = float(
                        (F.cross_entropy(out_s1[miss_args], ids_1d[miss_args + 1], reduction="sum") / ln2).item()
                    )
                else:
                    miss_bits = 0.0

                lm_call = out_s1[p_call].detach().to(torch.bfloat16)
                h_store = h_s1.detach().to(torch.bfloat16)
                est_bytes = int(lm_call.numel() * 2 + h_store.numel() * 2)
                keep_this_gpu = (device.type == "cuda") and (used_gpu + est_bytes <= max_gpu_bytes)
                if keep_this_gpu:
                    used_gpu += est_bytes
                    items.append((
                        ids_1d, h_store, lm_call, p_call,
                        dk_r, tgt_call, is_args, w_fit, miss_bits,
                    ))
                else:
                    items.append((
                        ids_1d.cpu(), h_store.cpu(), lm_call.cpu(), p_call.cpu(),
                        dk_r.cpu(), tgt_call.cpu(), is_args.cpu(), w_fit.cpu(), miss_bits,
                    ))
            del out_s1, h_s1
        return items, doc_bytes_loc, extra_miss_bits

    # Cap cached GPU features at 10 GiB per rank (spills seamlessly to CPU RAM if needed)
    max_gpu_bytes = 10 * 1024 * 1024 * 1024 if device.type == "cuda" else 0
    fit_items, _, _ = _extract_windows(fit_texts, max_gpu_bytes=max_gpu_bytes // 2)
    val_items, val_bytes_loc, val_extra_miss = _extract_windows(val_texts, max_gpu_bytes=max_gpu_bytes // 2)

    val_bytes_t = torch.tensor(float(val_bytes_loc.sum()), dtype=torch.float64, device=device)
    n_fit_glob = torch.tensor(len(fit_items), dtype=torch.long, device=device)
    if use_ddp:
        dist.all_reduce(val_bytes_t, op=dist.ReduceOp.SUM)
        dist.all_reduce(n_fit_glob, op=dist.ReduceOp.SUM)

    tot_val_bytes = float(val_bytes_t.item())
    if int(n_fit_glob.item()) == 0 or tot_val_bytes <= 0.0:
        return None, disabled_cfg, None, disabled_rc_cfg, {"status": "empty_cache", "fit_s": round(time.perf_counter() - t0, 2)}

    # Build deterministic pointer tables from run's tokenizer
    canon, emissions = PTR.build_pointer_tables(ctok, V=V)
    torch.manual_seed(777)
    ptr = PTR.MultiHeadSessionPointer(d_model=D, canon=canon, emissions=emissions, n_heads=n_heads, d_head=d_head).to(device)
    # Broadcast initial params from rank 0 so all ranks start bit-identical!
    if use_ddp and world > 1:
        for p in ptr.parameters():
            dist.broadcast(p.data, src=0)

    def _eval_val_bpb():
        ptr.eval()
        bits_ptr = torch.tensor(float(val_extra_miss), dtype=torch.float64, device=device)
        bits_base = torch.tensor(float(val_extra_miss), dtype=torch.float64, device=device)
        with torch.no_grad():
            for it in val_items:
                ids_i, h_i, lm_i, pos_i, dk_i, tgt_i, is_a, _wf, miss_b = it
                if ids_i.device != device:
                    ids_i = ids_i.to(device)
                    h_i = h_i.to(device)
                    lm_i = lm_i.to(device)
                    pos_i = pos_i.to(device)
                    dk_i = dk_i.to(device)
                    tgt_i = tgt_i.to(device)
                    is_a = is_a.to(device)
                st = ptr.prepare(ids_i, h_i, doc_keep=dk_i)
                nll_p, nll_b = ptr(ids_i, h_i, pos_i, lm_i, st, target=tgt_i, q_chunk=q_chunk)
                if is_a.any():
                    bits_ptr += (nll_p[is_a].double().sum() / ln2)
                    bits_base += (nll_b[is_a].double().sum() / ln2)
                bits_ptr += miss_b
                bits_base += miss_b
        if use_ddp:
            dist.all_reduce(bits_ptr, op=dist.ReduceOp.SUM)
            dist.all_reduce(bits_base, op=dist.ReduceOp.SUM)
        return float(bits_ptr.item()) / tot_val_bytes, float(bits_base.item()) / tot_val_bytes

    init_ptr_bpb, base_val_bpb = _eval_val_bpb()
    best_val_bpb = base_val_bpb
    best_sd = None
    best_step = 0

    n_steps = 12 if smoke_mode else int(steps)
    opt = torch.optim.AdamW(ptr.parameters(), lr=float(lr), weight_decay=1e-4)
    rng = np.random.default_rng(1337 + rank)
    eval_every = max(4, n_steps // 6)
    win_per_step = 2

    for stp in range(1, n_steps + 1):
        ptr.train()
        # Cosine LR decay `lr -> 0.1 * lr`
        prog = float(stp - 1) / float(max(1, n_steps - 1))
        lr_now = float(lr) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for grp in opt.param_groups:
            grp["lr"] = lr_now

        opt.zero_grad(set_to_none=True)
        has_local_loss = False
        if fit_items:
            k_pick = min(win_per_step, len(fit_items))
            idxs = rng.choice(len(fit_items), size=k_pick, replace=False) if len(fit_items) > k_pick else range(len(fit_items))
            loss_acc = None
            w_acc = 0.0
            for idx_w in idxs:
                ids_i, h_i, lm_i, pos_i, dk_i, tgt_i, _ia, w_f, _mb = fit_items[int(idx_w)]
                if ids_i.device != device:
                    ids_i = ids_i.to(device)
                    h_i = h_i.to(device)
                    lm_i = lm_i.to(device)
                    pos_i = pos_i.to(device)
                    dk_i = dk_i.to(device)
                    tgt_i = tgt_i.to(device)
                    w_f = w_f.to(device)
                st = ptr.prepare(ids_i, h_i, doc_keep=dk_i)
                nll_p, _ = ptr(ids_i, h_i, pos_i, lm_i, st, target=tgt_i, q_chunk=q_chunk)
                w_s = float(w_f.sum().item())
                if w_s > 0.0:
                    term = (nll_p * w_f).sum()
                    loss_acc = term if loss_acc is None else (loss_acc + term)
                    w_acc += w_s
            if loss_acc is not None and w_acc > 0.0:
                (loss_acc / w_acc).backward()
                has_local_loss = True

        if not has_local_loss:
            # Ensure every parameter has zero grad so DDP all_reduce never deadlocks!
            for p in ptr.parameters():
                if p.grad is None:
                    p.grad = torch.zeros_like(p)

        if use_ddp and world > 1:
            for p in ptr.parameters():
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)

        torch.nn.utils.clip_grad_norm_(ptr.parameters(), 1.0)
        opt.step()

        if stp % eval_every == 0 or stp == n_steps:
            val_bpb, _ = _eval_val_bpb()
            if val_bpb < best_val_bpb:
                best_val_bpb = val_bpb
                best_step = stp
                best_sd = {k: v.detach().cpu().clone() for k, v in ptr.state_dict().items()}

    val_gain = base_val_bpb - best_val_bpb
    min_gain = 0.0001 if smoke_mode else 0.0004
    if best_sd is not None and val_gain >= min_gain:
        ptr.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
        ptr.eval()
        ptr_cfg = {"enabled": True, "n_heads": int(n_heads), "d_head": int(d_head), "q_chunk": int(q_chunk)}
        ret_ptr = ptr
        status = f"enabled:step={best_step}"
    else:
        ptr_cfg = disabled_cfg
        ret_ptr = None
        status = f"rejected_gain:{val_gain:.6f}"

    ret_rc = None
    rc_cfg = disabled_rc_cfg
    rc_info = {"status": "disabled"}
    if use_rendercopy:
        ret_rc, rc_cfg, rc_info = _fit_rendercopy_on_items(
            fit_items, val_items, tot_val_bytes, ctok, device, rank, world, use_ddp,
            ptr=ret_ptr, q_chunk=q_chunk, role_tbl=w_helper._role_tbl, smoke_mode=smoke_mode,
        )

    del fit_items, val_items
    if device.type == "cuda":
        torch.cuda.empty_cache()

    cau_diff, st_diff = 0.0, 0.0
    if ret_ptr is not None or ret_rc is not None:
        if rank == 0:
            cau_diff, st_diff = verify_composed_causality(
                model, ctok, device, seq_len, dyn_cfg, head_fisher,
                pointer=ret_ptr, pointer_cfg=ptr_cfg, rendercopy=ret_rc,
            )
            chk_pair = [float(cau_diff), float(st_diff)]
        else:
            chk_pair = [0.0, 0.0]
        if use_ddp and world > 1:
            dist.broadcast_object_list(chk_pair, src=0)
        cau_diff, st_diff = float(chk_pair[0]), float(chk_pair[1])
        if not (math.isfinite(cau_diff) and cau_diff <= 1e-4 and math.isfinite(st_diff) and st_diff <= 1e-5):
            if ret_rc is not None:
                ret_rc = None
                rc_cfg = disabled_rc_cfg
                rc_info["status"] = f"rejected_safety:cau={cau_diff:.2e},st={st_diff:.2e}"
                if ret_ptr is not None:
                    if rank == 0:
                        cau_diff, st_diff = verify_composed_causality(
                            model, ctok, device, seq_len, dyn_cfg, head_fisher,
                            pointer=ret_ptr, pointer_cfg=ptr_cfg, rendercopy=None,
                        )
                        chk_pair = [float(cau_diff), float(st_diff)]
                    else:
                        chk_pair = [0.0, 0.0]
                    if use_ddp and world > 1:
                        dist.broadcast_object_list(chk_pair, src=0)
                    cau_diff, st_diff = float(chk_pair[0]), float(chk_pair[1])
            if ret_ptr is not None and not (math.isfinite(cau_diff) and cau_diff <= 1e-4 and math.isfinite(st_diff) and st_diff <= 1e-5):
                ptr_cfg = disabled_cfg
                ret_ptr = None
                status = f"rejected_safety:cau={cau_diff:.2e},st={st_diff:.2e}"

    info = {
        "status": status,
        "base_val_bpb": round(base_val_bpb, 6),
        "init_ptr_bpb": round(init_ptr_bpb, 6),
        "best_val_bpb": round(best_val_bpb, 6),
        "val_gain_bpb": round(val_gain, 6),
        "best_step": int(best_step),
        "val_bytes": int(round(tot_val_bytes)),
        "causal_max_diff": float(cau_diff),
        "stateless_max_diff": float(st_diff),
        "rendercopy": rc_info,
        "fit_s": round(time.perf_counter() - t0, 2),
    }
    return ret_ptr, ptr_cfg, ret_rc, rc_cfg, info


def verify_ensemble_causality(
    member_dirs: list,
    ctok: M.CopyTikTok,
    device: torch.device,
    weights: list,
    temps: list,
    ptr_h_member: int,
    pointer=None,
    pointer_cfg: dict = None,
    rendercopy=None,
    sample_texts: list = None,
):
    """Strict future-perturbation causality + statelessness check on the full `_EnsembleM`.

    Tests both (a) a synthetic `<eos>`+`<tool_response>`+`<tool_call>` sequence and
    (b) a real unseen holdout window up to 4096 tokens (high-magnitude logits + multi-chunk TTT).
    """
    members = []
    mem_cfgs = []
    for m_dir in member_dirs:
        m_obj, m_cfg = M._load_single_member(m_dir, ctok, device, load_pointer=False)
        members.append(m_obj)
        mem_cfgs.append(m_cfg)
    ctx = min(int(mc["model"]["seq_len"]) for mc in mem_cfgs)
    V = int(mem_cfgs[0]["model"]["vocab"])
    eos_id = int(mem_cfgs[0]["model"]["eos_id"])
    ens = M._EnsembleM(
        members=members, weights=weights, temps=temps,
        tok=ctok, device=device, context=ctx,
        pointer=pointer, pointer_cfg=pointer_cfg,
        ptr_h_member=ptr_h_member,
        rendercopy=rendercopy,
    )
    T = min(ctx, 1536)
    mid = T // 2 + 19
    if mid >= T - 8:
        mid = T // 2
    gen = torch.Generator(device="cpu").manual_seed(20260402)
    ids_a = torch.randint(0, V, (1, T), generator=gen, dtype=torch.long)
    tr_toks = ctok.encode('<tool_response>\n  1\tdef foo(x):\n  2\t    return "hi"\n</tool_response>\n')
    tc_toks = ctok.encode('<tool_call>\n{"name": "edit", "arguments": {"old_str": "def foo(x):\\n    return \\"hi\\""}}\n</tool_call>\n')
    if len(tr_toks) + len(tc_toks) < mid - 20:
        ins_tr = max(4, mid - len(tr_toks) - len(tc_toks) - 6)
        ids_a[0, ins_tr : ins_tr + len(tr_toks)] = torch.tensor(tr_toks, dtype=torch.long)
        ins_tc = ins_tr + len(tr_toks) + 2
        ids_a[0, ins_tc : ins_tc + len(tc_toks)] = torch.tensor(tc_toks, dtype=torch.long)
    elif len(tc_toks) < mid - 16:
        ins0 = max(4, mid - len(tc_toks) - 4)
        ids_a[0, ins0 : ins0 + len(tc_toks)] = torch.tensor(tc_toks, dtype=torch.long)
    ids_b = ids_a.clone()
    ids_b[0, mid + 1 :] = torch.randint(0, V, (T - mid - 1,), generator=gen, dtype=torch.long)
    if mid + 4 < T:
        ids_b[0, mid + 4] = eos_id
    out_a = ens.logits(ids_a).float()
    out_b = ens.logits(ids_b).float()
    out_a2 = ens.logits(ids_a).float()
    cau_diff = float((out_a[:, : mid + 1] - out_b[:, : mid + 1]).abs().max().item())
    st_diff = float((out_a - out_a2).abs().max().item())
    del out_a, out_b, out_a2

    # Real-text multi-chunk high-magnitude logit causality stress test (per H100 BF16 ULP lessons)
    if sample_texts:
        real_toks = []
        target_len = min(ctx, 4096)
        for txt in sample_texts[:6]:
            if len(real_toks) >= target_len:
                break
            enc = ctok.encode(txt)
            if enc:
                real_toks.extend(enc)
                real_toks.append(eos_id)
        if len(real_toks) >= 512:
            T_r = min(len(real_toks), target_len)
            mid_r = T_r // 2 + 37
            if mid_r >= T_r - 16:
                mid_r = T_r // 2
            ra = torch.tensor(real_toks[:T_r], dtype=torch.long).unsqueeze(0)
            rb = ra.clone()
            rb[0, mid_r + 1 :] = torch.randint(0, V, (T_r - mid_r - 1,), generator=gen, dtype=torch.long)
            oa = ens.logits(ra).float()
            ob = ens.logits(rb).float()
            oa2 = ens.logits(ra).float()
            cau_diff = max(cau_diff, float((oa[:, : mid_r + 1] - ob[:, : mid_r + 1]).abs().max().item()))
            st_diff = max(st_diff, float((oa - oa2).abs().max().item()))
            del oa, ob, oa2

    del ens, members
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return cau_diff, st_diff


def calibrate_ensemble_and_fit_pointer(
    member_dirs: list,
    ctok: M.CopyTikTok,
    fit_texts: list,
    val_texts: list,
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    use_pointer: bool = True,
    use_rendercopy: bool = True,
    n_heads: int = 2,
    d_head: int = 64,
    steps: int = 140,
    lr: float = 3e-3,
    q_chunk: int = 512,
    smoke_mode: bool = False,
):
    """Calibrate log-probability ensemble `(weights, temps)` on unseen-repo `val_texts` and fit a
    joint `MultiHeadSessionPointer` on post-TTT ensemble log-probabilities (`fit_texts`), loading
    only ONE member onto GPU at a time so peak VRAM equals a single model.
    """
    t0 = time.perf_counter()
    n_mem = len(member_dirs)
    assert n_mem >= 2, "calibrate_ensemble_and_fit_pointer requires >= 2 members"
    ln2 = math.log(2.0)

    # Load member_0 config briefly for V, role_tbl, and window preparation
    m0_obj, m0_cfg = M._load_single_member(member_dirs[0], ctok, device, load_pointer=False)
    V = int(m0_cfg["model"]["vocab"])
    role_tbl = m0_obj._role_tbl
    val_wins, val_bytes_loc = _prepare_eval_windows(
        m0_obj, val_texts, seq_len, min_doc_toks=64, rank=rank, world=world, smoke_mode=smoke_mode, use_ddp=use_ddp
    )
    fit_wins = []
    if (use_pointer or use_rendercopy) and fit_texts:
        fit_wins, _ = _prepare_eval_windows(
            m0_obj, fit_texts, seq_len, min_doc_toks=64, rank=rank, world=world, smoke_mode=smoke_mode, use_ddp=use_ddp
        )

    val_bytes_t = torch.tensor(float(val_bytes_loc.sum()), dtype=torch.float64, device=device)
    if use_ddp:
        dist.all_reduce(val_bytes_t, op=dist.ReduceOp.SUM)
    tot_val_bytes = float(val_bytes_t.item())

    # Precompute `pos_args_all` and `p_call` indices for each val window
    val_meta = []
    for (d_idx, sf, win_ids_list, win_mask_np) in val_wins:
        T_w = len(win_ids_list)
        ids_cpu_1d = torch.tensor(win_ids_list, dtype=torch.long)
        args_mask_t = torch.from_numpy(win_mask_np).to(dtype=torch.bool)
        sel_mask = args_mask_t[sf:T_w]
        pos_args = torch.nonzero(sel_mask, as_tuple=False).reshape(-1) + (sf - 1)
        tgt_args = ids_cpu_1d[pos_args + 1]
        p_call_all = PTR.causal_tool_call_positions_from_role_tbl(win_ids_list, role_tbl, torch.device("cpu"))
        p_call = p_call_all[(p_call_all >= (sf - 1)) & (p_call_all < (T_w - 1))]
        in_call = torch.zeros(T_w, dtype=torch.bool)
        if p_call.numel() > 0:
            in_call[p_call] = True
        miss_args = pos_args[~in_call[pos_args]]
        val_meta.append((win_ids_list, sf, args_mask_t, pos_args, tgt_args, p_call, miss_args))

    # Pass 1: Member-by-member post-TTT evaluation on `val_wins` (stores compact BF16 `tool_args` logits)
    member_bits = torch.zeros(n_mem, dtype=torch.float64, device=device)
    member_hiddens = []
    val_args_logits = [[] for _ in range(len(val_meta))]  # per window: list of [n_args, V] bf16 CPU tensors
    for mi in range(n_mem):
        if mi == 0:
            mem_m, cfg_m = m0_obj, m0_cfg
        else:
            mem_m, cfg_m = M._load_single_member(member_dirs[mi], ctok, device, load_pointer=False)
        member_hiddens.append(int(cfg_m["model"]["hidden"]))
        for wi, (win_ids_list, _sf, _am, pos_args, tgt_args, _pc, _ma) in enumerate(val_meta):
            if pos_args.numel() == 0:
                val_args_logits[wi].append(None)
                continue
            ids_1d = torch.tensor(win_ids_list, dtype=torch.long, device=device)
            out_m, _, _ = mem_m.stage1_forward_row(ids_1d, win_ids_list, return_hidden=False)
            with torch.no_grad():
                lg_a = out_m[pos_args.to(device)]
                nll_sum = F.cross_entropy(lg_a.float(), tgt_args.to(device), reduction="sum") / ln2
                member_bits[mi] += nll_sum.to(torch.float64)
                val_args_logits[wi].append(lg_a.detach().to(torch.bfloat16).cpu())
            del out_m, ids_1d
        del mem_m
        if mi == 0:
            m0_obj = None
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if use_ddp:
        dist.all_reduce(member_bits, op=dist.ReduceOp.SUM)
    member_bpbs = [
        float(member_bits[mi].item()) / max(1.0, tot_val_bytes) for mi in range(n_mem)
    ]
    ptr_h_member = int(np.argmin(member_bpbs))
    best_single_bpb = float(min(member_bpbs))

    # Pass 2: Calibrate ensemble `(weights, temps)` on `val_args_logits`
    def _eval_ens_params(weights_t: torch.Tensor, temps_t: torch.Tensor, need_grad: bool = False):
        lw = weights_t.clamp_min(1e-12).log()
        bits_acc = torch.zeros((), dtype=torch.float64, device=device)
        loss_acc = None
        tok_cnt = 0
        ctx_mgr = torch.enable_grad() if need_grad else torch.no_grad()
        with ctx_mgr:
            for wi, (_wid, _sf, _am, pos_args, tgt_args, _pc, _ma) in enumerate(val_meta):
                if pos_args.numel() == 0:
                    continue
                tgt_g = tgt_args.to(device)
                lp_ens = None
                for mi in range(n_mem):
                    lg = val_args_logits[wi][mi].to(device=device, dtype=torch.float32)
                    lp_m = F.log_softmax(lg / temps_t[mi], dim=-1) + lw[mi]
                    lp_ens = lp_m if lp_ens is None else torch.logaddexp(lp_ens, lp_m)
                nll = -lp_ens.gather(1, tgt_g[:, None]).squeeze(1)
                if need_grad:
                    s_nll = nll.sum()
                    loss_acc = s_nll if loss_acc is None else (loss_acc + s_nll)
                    tok_cnt += int(tgt_g.numel())
                bits_acc = bits_acc + (nll.detach().double().sum() / ln2)
        return bits_acc, loss_acc, tok_cnt

    eq_w = torch.full((n_mem,), 1.0 / float(n_mem), dtype=torch.float32, device=device)
    eq_t = torch.ones((n_mem,), dtype=torch.float32, device=device)
    eq_bits, _, _ = _eval_ens_params(eq_w, eq_t, need_grad=False)
    if use_ddp:
        dist.all_reduce(eq_bits, op=dist.ReduceOp.SUM)
    eq_bpb = float(eq_bits.item()) / max(1.0, tot_val_bytes)

    # Optimize `log_w` (anchor member 0 = 0) and `log_tau` via 60 synchronized Adam steps
    raw_w = torch.zeros(n_mem, dtype=torch.float32, device=device, requires_grad=True)
    raw_tau = torch.zeros(n_mem, dtype=torch.float32, device=device, requires_grad=True)
    opt_ens = torch.optim.Adam([raw_w, raw_tau], lr=0.05)
    best_cal_bpb = eq_bpb
    best_w_list = [1.0 / float(n_mem)] * n_mem
    best_t_list = [1.0] * n_mem
    cal_steps = 12 if smoke_mode else 60
    if tot_val_bytes > 0.0:
        for _stp in range(cal_steps):
            opt_ens.zero_grad(set_to_none=True)
            w_cur = torch.softmax(raw_w, dim=0).clamp(min=0.05)
            w_cur = w_cur / w_cur.sum()
            t_cur = torch.exp(raw_tau.clamp(-0.28, 0.30))  # ~[0.75, 1.35]
            bits_c, loss_c, cnt_c = _eval_ens_params(w_cur, t_cur, need_grad=True)
            cnt_t = torch.tensor(float(cnt_c), dtype=torch.float64, device=device)
            if use_ddp:
                dist.all_reduce(bits_c, op=dist.ReduceOp.SUM)
                dist.all_reduce(cnt_t, op=dist.ReduceOp.SUM)
            tot_cnt = max(1.0, float(cnt_t.item()))
            if loss_c is not None:
                (loss_c / tot_cnt).backward()
            else:
                (raw_w.sum() * 0.0 + raw_tau.sum() * 0.0).backward()
            if use_ddp and world > 1:
                dist.all_reduce(raw_w.grad, op=dist.ReduceOp.SUM)
                dist.all_reduce(raw_tau.grad, op=dist.ReduceOp.SUM)
            raw_w.grad[0] = 0.0
            opt_ens.step()
            cur_bpb = float(bits_c.item()) / tot_val_bytes
            if cur_bpb < best_cal_bpb - 1e-6:
                best_cal_bpb = cur_bpb
                best_w_list = [round(float(x), 6) for x in w_cur.detach().cpu().tolist()]
                best_t_list = [round(float(x), 6) for x in t_cur.detach().cpu().tolist()]

    # Require >= 0.00015 BPB gain over equal weights to adopt tuned `(weights, temps)`
    if (eq_bpb - best_cal_bpb) >= (0.00005 if smoke_mode else 0.00015):
        chosen_w, chosen_t, ens_val_bpb = best_w_list, best_t_list, best_cal_bpb
        cal_mode = "calibrated_w_tau"
    else:
        chosen_w = [round(1.0 / float(n_mem), 6)] * n_mem
        chosen_t = [1.0] * n_mem
        ens_val_bpb = eq_bpb
        cal_mode = "equal_weight"

    # Normalize chosen weights cleanly
    s_w = sum(chosen_w)
    chosen_w = [float(x) / s_w for x in chosen_w]
    del val_args_logits
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Pass 3: Joint `MultiHeadSessionPointer` + `RenderCopyBonus` fitting on post-TTT ensemble log-probs
    disabled_ptr_cfg = {"enabled": False, "n_heads": int(n_heads), "d_head": int(d_head), "q_chunk": int(q_chunk)}
    disabled_rc_cfg = {"enabled": False, "q_chunk": int(q_chunk)}
    ret_ptr = None
    ptr_cfg = disabled_ptr_cfg
    ptr_info = {"status": "disabled"}
    ret_rc = None
    rc_cfg = disabled_rc_cfg
    rc_info = {"status": "disabled"}

    if (use_pointer or use_rendercopy) and fit_wins and val_wins and tot_val_bytes > 0.0:
        D_ptr = member_hiddens[ptr_h_member]
        log_w_f = [math.log(max(1e-12, w)) for w in chosen_w]

        def _prep_ptr_meta(wins, keep_miss_only: bool = False):
            out_m = []
            for (d_idx, sf, win_ids_list, win_mask_np) in wins:
                T_w = len(win_ids_list)
                ids_cpu = torch.tensor(win_ids_list, dtype=torch.long)
                p_call_all = PTR.causal_tool_call_positions_from_role_tbl(win_ids_list, role_tbl, torch.device("cpu"))
                p_call = p_call_all[(p_call_all >= (sf - 1)) & (p_call_all < (T_w - 1))]
                args_mask_t = torch.from_numpy(win_mask_np).to(dtype=torch.bool)
                sel_mask = args_mask_t[sf:T_w]
                pos_args_all = torch.nonzero(sel_mask, as_tuple=False).reshape(-1) + (sf - 1)
                if p_call.numel() == 0 and (not keep_miss_only or pos_args_all.numel() == 0):
                    continue
                is_args = args_mask_t[p_call + 1] if p_call.numel() > 0 else torch.zeros(0, dtype=torch.bool)
                tgt_call = ids_cpu[p_call + 1] if p_call.numel() > 0 else torch.zeros(0, dtype=torch.long)
                w_fit = torch.where(is_args, torch.ones(tgt_call.shape, dtype=torch.float32), torch.full(tgt_call.shape, 0.20, dtype=torch.float32))
                in_call = torch.zeros(T_w, dtype=torch.bool)
                if p_call.numel() > 0:
                    in_call[p_call] = True
                miss_args = pos_args_all[~in_call[pos_args_all]]
                out_m.append({
                    "ids_list": win_ids_list,
                    "ids_cpu": ids_cpu,
                    "p_call": p_call,
                    "tgt_call": tgt_call,
                    "is_args": is_args,
                    "w_fit": w_fit,
                    "miss_args": miss_args,
                    "lp_ens": None,
                    "miss_lp": None,
                    "h_store": None,
                    "dk_r": None,
                })
            return out_m

        fit_meta = _prep_ptr_meta(fit_wins, keep_miss_only=False)
        val_p_meta = _prep_ptr_meta(val_wins, keep_miss_only=True)

        # Accumulate post-TTT ensemble log-probs one member at a time!
        for mi in range(n_mem):
            mem_m, _ = M._load_single_member(member_dirs[mi], ctok, device, load_pointer=False)
            tau_m = float(chosen_t[mi])
            lw_m = float(log_w_f[mi])
            need_h = (mi == ptr_h_member)
            for bucket in (fit_meta, val_p_meta):
                for rec in bucket:
                    has_pc = rec["p_call"].numel() > 0
                    ids_1d = rec["ids_cpu"].to(device)
                    out_m, h_m, dk_m = mem_m.stage1_forward_row(ids_1d, rec["ids_list"], return_hidden=(need_h and has_pc))
                    with torch.no_grad():
                        if has_pc:
                            pc_d = rec["p_call"].to(device)
                            lg_c = out_m[pc_d].float()
                            if abs(tau_m - 1.0) > 1e-6:
                                lg_c = lg_c / tau_m
                            lp_c = (F.log_softmax(lg_c, dim=-1) + lw_m).cpu()
                            rec["lp_ens"] = lp_c if rec["lp_ens"] is None else torch.logaddexp(rec["lp_ens"], lp_c)
                            if need_h:
                                rec["h_store"] = h_m.detach().to(torch.bfloat16).cpu()
                                rec["dk_r"] = dk_m.detach().cpu()
                        if rec["miss_args"].numel() > 0:
                            ma_d = rec["miss_args"].to(device)
                            lg_ma = out_m[ma_d].float()
                            if abs(tau_m - 1.0) > 1e-6:
                                lg_ma = lg_ma / tau_m
                            lp_ma = (F.log_softmax(lg_ma, dim=-1) + lw_m).cpu()
                            rec["miss_lp"] = lp_ma if rec["miss_lp"] is None else torch.logaddexp(rec["miss_lp"], lp_ma)
                    del out_m, h_m, ids_1d
            del mem_m
            if device.type == "cuda":
                torch.cuda.empty_cache()

        def _finalize_items(meta_list, max_gpu_bytes: int):
            items = []
            extra_miss = 0.0
            used_gpu = 0
            for rec in meta_list:
                if rec["miss_args"].numel() > 0 and rec["miss_lp"] is not None:
                    tgt_ma = rec["ids_cpu"][rec["miss_args"] + 1]
                    miss_bits = float((-rec["miss_lp"].gather(1, tgt_ma[:, None]).sum() / ln2).item())
                else:
                    miss_bits = 0.0
                if rec["p_call"].numel() == 0:
                    extra_miss += miss_bits
                    rec.clear()
                    continue
                lm_call = rec["lp_ens"].to(torch.bfloat16)
                h_store = rec["h_store"]
                est_bytes = int(lm_call.numel() * 2 + h_store.numel() * 2)
                keep_gpu = (device.type == "cuda") and (used_gpu + est_bytes <= max_gpu_bytes)
                if keep_gpu:
                    used_gpu += est_bytes
                    items.append((
                        rec["ids_cpu"].to(device), h_store.to(device), lm_call.to(device),
                        rec["p_call"].to(device), rec["dk_r"].to(device),
                        rec["tgt_call"].to(device), rec["is_args"].to(device),
                        rec["w_fit"].to(device), miss_bits,
                    ))
                else:
                    items.append((
                        rec["ids_cpu"], h_store, lm_call, rec["p_call"], rec["dk_r"],
                        rec["tgt_call"], rec["is_args"], rec["w_fit"], miss_bits,
                    ))
                rec.clear()
            return items, extra_miss

        max_gpu_bytes = 10 * 1024 * 1024 * 1024 if device.type == "cuda" else 0
        fit_items, _ = _finalize_items(fit_meta, max_gpu_bytes=max_gpu_bytes // 2)
        val_items, val_extra_miss = _finalize_items(val_p_meta, max_gpu_bytes=max_gpu_bytes // 2)

        if use_pointer:
            canon, emissions = PTR.build_pointer_tables(ctok, V=V)
            torch.manual_seed(777)
            ptr = PTR.MultiHeadSessionPointer(
                d_model=D_ptr, canon=canon, emissions=emissions, n_heads=n_heads, d_head=d_head
            ).to(device)
            if use_ddp and world > 1:
                for p in ptr.parameters():
                    dist.broadcast(p.data, src=0)

            def _eval_ptr_val():
                ptr.eval()
                bits_p = torch.tensor(float(val_extra_miss), dtype=torch.float64, device=device)
                bits_b = torch.tensor(float(val_extra_miss), dtype=torch.float64, device=device)
                with torch.no_grad():
                    for it in val_items:
                        ids_i, h_i, lm_i, pos_i, dk_i, tgt_i, is_a, _wf, miss_b = it
                        if ids_i.device != device:
                            ids_i, h_i, lm_i = ids_i.to(device), h_i.to(device), lm_i.to(device)
                            pos_i, dk_i, tgt_i, is_a = pos_i.to(device), dk_i.to(device), tgt_i.to(device), is_a.to(device)
                        st = ptr.prepare(ids_i, h_i, doc_keep=dk_i)
                        nll_p, nll_b = ptr(ids_i, h_i, pos_i, lm_i, st, target=tgt_i, q_chunk=q_chunk)
                        if is_a.any():
                            bits_p += (nll_p[is_a].double().sum() / ln2)
                            bits_b += (nll_b[is_a].double().sum() / ln2)
                        bits_p += miss_b
                        bits_b += miss_b
                if use_ddp:
                    dist.all_reduce(bits_p, op=dist.ReduceOp.SUM)
                    dist.all_reduce(bits_b, op=dist.ReduceOp.SUM)
                return float(bits_p.item()) / tot_val_bytes, float(bits_b.item()) / tot_val_bytes

            init_ptr_bpb, base_ptr_bpb = _eval_ptr_val()
            best_ptr_bpb = base_ptr_bpb
            best_sd = None
            best_step = 0
            n_steps = 12 if smoke_mode else int(steps)
            opt_p = torch.optim.AdamW(ptr.parameters(), lr=float(lr), weight_decay=1e-4)
            rng = np.random.default_rng(1337 + rank)
            eval_every = max(4, n_steps // 6)

            for stp in range(1, n_steps + 1):
                ptr.train()
                prog = float(stp - 1) / float(max(1, n_steps - 1))
                lr_now = float(lr) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                for grp in opt_p.param_groups:
                    grp["lr"] = lr_now
                opt_p.zero_grad(set_to_none=True)
                has_local = False
                if fit_items:
                    k_pick = min(2, len(fit_items))
                    idxs = rng.choice(len(fit_items), size=k_pick, replace=False) if len(fit_items) > k_pick else range(len(fit_items))
                    loss_acc = None
                    w_acc = 0.0
                    for idx_w in idxs:
                        ids_i, h_i, lm_i, pos_i, dk_i, tgt_i, _ia, w_f, _mb = fit_items[int(idx_w)]
                        if ids_i.device != device:
                            ids_i, h_i, lm_i = ids_i.to(device), h_i.to(device), lm_i.to(device)
                            pos_i, dk_i, tgt_i, w_f = pos_i.to(device), dk_i.to(device), tgt_i.to(device), w_f.to(device)
                        st = ptr.prepare(ids_i, h_i, doc_keep=dk_i)
                        nll_p, _ = ptr(ids_i, h_i, pos_i, lm_i, st, target=tgt_i, q_chunk=q_chunk)
                        w_s = float(w_f.sum().item())
                        if w_s > 0.0:
                            term = (nll_p * w_f).sum()
                            loss_acc = term if loss_acc is None else (loss_acc + term)
                            w_acc += w_s
                    if loss_acc is not None and w_acc > 0.0:
                        (loss_acc / w_acc).backward()
                        has_local = True
                if not has_local:
                    for p in ptr.parameters():
                        if p.grad is None:
                            p.grad = torch.zeros_like(p)
                if use_ddp and world > 1:
                    for p in ptr.parameters():
                        if p.grad is None:
                            p.grad = torch.zeros_like(p)
                        dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
                torch.nn.utils.clip_grad_norm_(ptr.parameters(), 1.0)
                opt_p.step()
                if stp % eval_every == 0 or stp == n_steps:
                    vb, _ = _eval_ptr_val()
                    if vb < best_ptr_bpb:
                        best_ptr_bpb = vb
                        best_step = stp
                        best_sd = {k: v.detach().cpu().clone() for k, v in ptr.state_dict().items()}

            val_gain = base_ptr_bpb - best_ptr_bpb
            min_gain = 0.0001 if smoke_mode else 0.0004
            if best_sd is not None and val_gain >= min_gain:
                ptr.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
                ptr.eval()
                ptr_cfg = {"enabled": True, "n_heads": int(n_heads), "d_head": int(d_head), "q_chunk": int(q_chunk)}
                ret_ptr = ptr
                ptr_status = f"enabled:step={best_step}"
            else:
                ptr_status = f"rejected_gain:{val_gain:.6f}"
            ptr_info = {
                "status": ptr_status,
                "base_val_bpb": round(base_ptr_bpb, 6),
                "init_ptr_bpb": round(init_ptr_bpb, 6),
                "best_val_bpb": round(best_ptr_bpb, 6),
                "val_gain_bpb": round(val_gain, 6),
                "best_step": int(best_step),
            }

        if use_rendercopy:
            ret_rc, rc_cfg, rc_info = _fit_rendercopy_on_items(
                fit_items, val_items, tot_val_bytes, ctok, device, rank, world, use_ddp,
                ptr=ret_ptr, q_chunk=q_chunk, role_tbl=role_tbl, smoke_mode=smoke_mode,
            )

        del fit_items, val_items
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Final full `_EnsembleM` causality & statelessness verification on rank 0
    if rank == 0:
        cau_diff, st_diff = verify_ensemble_causality(
            member_dirs, ctok, device, chosen_w, chosen_t, ptr_h_member,
            pointer=ret_ptr, pointer_cfg=ptr_cfg, rendercopy=ret_rc,
            sample_texts=val_texts,
        )
        chk = [float(cau_diff), float(st_diff)]
    else:
        chk = [0.0, 0.0]
    if use_ddp and world > 1:
        dist.broadcast_object_list(chk, src=0)
    cau_diff, st_diff = float(chk[0]), float(chk[1])
    if not (math.isfinite(cau_diff) and cau_diff <= 1e-4 and math.isfinite(st_diff) and st_diff <= 1e-5):
        if ret_rc is not None:
            ret_rc = None
            rc_cfg = disabled_rc_cfg
            rc_info["status"] = f"rejected_safety:cau={cau_diff:.2e},st={st_diff:.2e}"
            if rank == 0:
                cau_diff, st_diff = verify_ensemble_causality(
                    member_dirs, ctok, device, chosen_w, chosen_t, ptr_h_member,
                    pointer=ret_ptr, pointer_cfg=ptr_cfg, rendercopy=None,
                    sample_texts=val_texts,
                )
                chk = [float(cau_diff), float(st_diff)]
            else:
                chk = [0.0, 0.0]
            if use_ddp and world > 1:
                dist.broadcast_object_list(chk, src=0)
            cau_diff, st_diff = float(chk[0]), float(chk[1])
        if ret_ptr is not None and not (math.isfinite(cau_diff) and cau_diff <= 1e-4 and math.isfinite(st_diff) and st_diff <= 1e-5):
            ret_ptr = None
            ptr_cfg = disabled_ptr_cfg
            ptr_info["status"] = f"rejected_safety:cau={cau_diff:.2e},st={st_diff:.2e}"

    ens_cfg = {
        "enabled": True,
        "members": [os.path.basename(os.path.normpath(d)) for d in member_dirs],
        "weights": [round(float(x), 6) for x in chosen_w],
        "temps": [round(float(x), 6) for x in chosen_t],
        "ptr_h_member": int(ptr_h_member),
    }
    ens_info = {
        "cal_mode": cal_mode,
        "member_val_bpbs": [round(x, 6) for x in member_bpbs],
        "best_single_bpb": round(best_single_bpb, 6),
        "equal_ens_bpb": round(eq_bpb, 6),
        "ens_val_bpb": round(ens_val_bpb, 6),
        "ens_gain_over_best_single": round(best_single_bpb - ens_val_bpb, 6),
        "weights": ens_cfg["weights"],
        "temps": ens_cfg["temps"],
        "ptr_h_member": int(ptr_h_member),
        "causal_max_diff": float(cau_diff),
        "stateless_max_diff": float(st_diff),
        "pointer": ptr_info,
        "rendercopy": rc_info,
        "cal_s": round(time.perf_counter() - t0, 2),
    }
    return ens_cfg, ret_ptr, ptr_cfg, ret_rc, rc_cfg, ens_info

