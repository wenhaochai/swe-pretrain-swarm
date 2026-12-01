"""Out-of-sample 4-stage Wolpert calibration:
  Stage 1: Sphere-SWA vs Final monotonic holdout gate (`eval_model_bpb_on_texts`)
  Stage 2: ZeroStale-Wdown + 3TS Spherical Head DynEval ( + optional Multi-Member Ensemble weights )
  Stage 3: 4-Emission GutterSessionPointer (Phase A diverse warmup + Phase B out-of-sample Wolpert fit)
  Stage 4: UnixRenderCopy (`R.Bonus`, partition-exact `exact_nll_delta` fit + `cal_val` monotonic gate)

All distributed collectives use LPT window-balanced rank sharding (`KNOWN_FAILURES.md` #2).
"""
import math
import os
import time
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import model as M
import rendercopy as R
from pointer import SessionPointer, build_gutter_tables, call_positions


def _lpt_shard_specs(specs: list, rank: int, world: int) -> list:
    """Assigns variable-length window specs across `world` ranks by Longest-Processing-Time-First (LPT)
    so every GPU processes nearly identical total window tokens before NCCL `all_reduce`.
    """
    if world <= 1 or not specs:
        return specs
    order = sorted(range(len(specs)), key=lambda i: (-len(specs[i]["win_ids_list"]), i))
    loads = [0] * world
    mine = []
    for idx in order:
        r_min = min(range(world), key=lambda r: (loads[r], r))
        loads[r_min] += len(specs[idx]["win_ids_list"])
        if r_min == rank:
            mine.append(specs[idx])
    return mine


def _iter_bpb_windows(ids_list: list, a_mask: np.ndarray, T: int, bos_id: int):
    """Yields `(sf, win_ids_list, win_mask_np)` matching `nanotb.bpb.token_bits` windowing & BOS prepending."""
    n_tok = len(ids_list)
    if n_tok == 0:
        return
    has_bos = bos_id is not None and int(bos_id) >= 0
    L = max(2, int(T) - (1 if has_bos else 0))
    S = max(1, L // 2)
    first_id = int(ids_list[0])
    lo, prev = 0, 0
    while True:
        hi = min(n_tok, lo + L)
        prepend = has_bos and not (lo == 0 and first_id == int(bos_id))
        off = 1 if prepend else 0
        s_eff = max(prev, lo + 1 - off)
        if s_eff < hi:
            sf = s_eff - lo + off
            if prepend:
                win_ids = [int(bos_id)] + ids_list[lo:hi]
                win_mask = np.concatenate((np.zeros(1, dtype=bool), a_mask[lo:hi]))
            else:
                win_ids = ids_list[lo:hi]
                win_mask = a_mask[lo:hi]
            if len(win_ids) > sf and bool(win_mask[sf:].any()):
                yield sf, win_ids, win_mask
        if hi >= n_tok:
            break
        prev = hi
        lo += S


def eval_model_bpb_on_texts(
    model: M.MHGAU,
    ctok: M.CopyTikTok,
    texts: list,
    span_mask_fn,
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    smoke_mode: bool = False,
) -> float:
    """Fast LPT-balanced static BPB evaluation on unseen `ptr_fit` texts (used for Sphere-SWA vs Final gating)."""
    T = int(seq_len)
    eos_id = int(model.c["eos_id"])
    ln2 = math.log(2.0)
    static_cfg = {"enabled": False, "lr_head": 0.0}
    w_helper = M._M(model, ctok, device, T, dyn_cfg=static_cfg)
    eot_id_h = int(w_helper.eot_id)
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = M.rope_tables(T, r_dim, model.c["rope_theta"], device)
    W_t = model.lm_head.weight.detach().float().t()

    specs = []
    doc_bytes = np.zeros(max(1, len(texts)), dtype=np.float64)
    for li, text in enumerate(texts):
        if not text:
            continue
        if smoke_mode and len(text) > T * 8:
            text = text[: T * 8]
        ids_list = w_helper.tokenize(text)
        if len(ids_list) <= 16:
            continue
        a_mask, a_bytes = span_mask_fn(text, w_helper)
        if a_bytes <= 0 or a_mask is None:
            continue
        doc_bytes[li] = float(a_bytes)
        for sf, win_ids, win_mask in _iter_bpb_windows(ids_list, a_mask, T, w_helper.bos_id):
            specs.append({"li": li, "sf": sf, "win_ids_list": win_ids, "win_mask_np": win_mask})

    tot_bytes = float(doc_bytes.sum())
    if tot_bytes <= 0.0 or not specs:
        return 0.0

    my_specs = _lpt_shard_specs(specs, rank, world)
    bits_acc = torch.zeros((1,), dtype=torch.float64, device=device)
    model.eval()
    with torch.no_grad():
        for sp in my_specs:
            win_ids = sp["win_ids_list"]
            Tw = len(win_ids)
            sf = sp["sf"]
            ids_2d = torch.tensor([win_ids], dtype=torch.long, device=device)
            cu_r, _, pos_r, dk_r = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
            cos_r = rope_cos.index_select(0, pos_r)
            sin_r = rope_sin.index_select(0, pos_r)
            ids_1d = ids_2d.reshape(-1)
            lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
            sink_r = (~dk_r) | (ids_1d == eot_id_h) if eot_id_h >= 0 else (~dk_r)
            h = model.hidden(ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, Tw), log_pos=lp_r, sink_local=sink_r)
            sel = torch.from_numpy(sp["win_mask_np"][sf:Tw]).to(device=device, dtype=torch.bool)
            pos_eval = torch.arange(sf - 1, Tw - 1, device=device, dtype=torch.long)[sel]
            tgt_eval = ids_1d[sf:Tw][sel]
            for a in range(0, pos_eval.numel(), 4096):
                sl = slice(a, a + 4096)
                lg = h.index_select(0, pos_eval[sl]).float() @ W_t
                nll_b = F.cross_entropy(lg, tgt_eval[sl], reduction="sum") / ln2
                bits_acc += float(nll_b.double().item())

    if use_ddp and world > 1:
        dist.all_reduce(bits_acc, op=dist.ReduceOp.SUM)
    return float(bits_acc.item() / tot_bytes)


def verify_stack_causality(
    model: M.MHGAU,
    ctok: M.CopyTikTok,
    device: torch.device,
    seq_len: int,
    dyn_cfg: dict,
    head_fisher: torch.Tensor,
    pointer: SessionPointer,
    rendercopy_net=None,
    extra_members=None,
    ens_weights=None,
) -> float:
    """Prefix-invariance causality check on the full stacked
    `(ensemble + ZeroStale-Wdown+3TS + GutterSessionPointer + UnixRenderCopy)` wrapper.
    """
    sample_txt = (
        "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\nFix foo.py<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n<think>Let us inspect foo.py.</think>\n"
        '<tool_call>{"name": "str_replace_editor", "arguments": {"command": "view", "path": "/workspace/foo.py"}}</tool_call><|eot_id|>'
        "<|start_header_id|>tool<|end_header_id|>\n<tool_response>\n     1\tdef compute_alpha(x, y):\n     2\t    return x + 2 * y\n</tool_response><|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n<think>Update return.</think>\n"
        '<tool_call>{"name": "str_replace_editor", "arguments": {"command": "str_replace", "path": "/workspace/foo.py", '
        '"old_str": "def compute_alpha(x, y):\\n    return x + 2 * y", "new_str": "def compute_alpha(x, y):\\n    return x + 3 * y"}}</tool_call><|eot_id|>'
    )
    w_test = M._M(
        model,
        ctok,
        device,
        seq_len,
        dyn_cfg=dyn_cfg,
        head_fisher=head_fisher,
        pointer=pointer,
        rendercopy_net=rendercopy_net,
        extra_members=extra_members,
        ens_weights=ens_weights,
    )
    enc = w_test.tokenize(sample_txt)
    while len(enc) < min(int(seq_len), 512):
        enc = enc + enc
    T_test = min(int(seq_len), 512, len(enc))
    if T_test < 32:
        return 0.0
    V = int(ctok.vocab_size)
    ids1 = torch.tensor([enc[:T_test]], dtype=torch.long)
    out1 = w_test.logits(ids1).float()
    if not torch.isfinite(out1).all():
        return float("inf")
    worst = 0.0
    for cut in (max(8, T_test // 3), max(16, (2 * T_test) // 3)):
        if cut >= T_test:
            continue
        ids2 = ids1.clone()
        ids2[:, cut:] = (ids2[:, cut:] + 19) % V
        if w_test.eot_id >= 0 and cut + 2 < T_test:
            ids2[0, cut + 1] = int(w_test.eot_id)
        if w_test.tc_enter_id >= 0 and cut + 4 < T_test:
            ids2[0, cut + 3] = int(w_test.tc_enter_id)
        out2 = w_test.logits(ids2)[:, :cut, :].float()
        if not torch.isfinite(out2).all():
            return float("inf")
        worst = max(worst, float((out1[:, :cut, :] - out2).abs().max().item()))
    return worst


def _eval_pointer_on_window(
    pointer: SessionPointer,
    ids_1d: torch.Tensor,
    h_static: torch.Tensor,
    h_mid: torch.Tensor,
    dk_r: torch.Tensor,
    base_logits: torch.Tensor,
    tc_enter_id: int,
    tc_leave_id: int,
    eot_id: int,
    eos_id: int,
) -> torch.Tensor:
    out = base_logits.clone()
    all_ix = call_positions(ids_1d, tc_enter_id, tc_leave_id, eot_id)
    if all_ix.numel() == 0:
        return out
    state = pointer.prepare(ids_1d, h_static, doc_keep=dk_r, eos_id=eos_id, h_mid=h_mid)
    for ix in all_ix.split(128):
        if ix.numel() > 0:
            out[ix] = pointer(ids_1d, h_static, ix, out[ix], state)
    return out


def _eval_member_window_logits(
    mdl: M.MHGAU,
    Wh0: torch.Tensor,
    h_static: torch.Tensor,
    x_mid,
    act_last,
    ids_1d: torch.Tensor,
    w_tgt: torch.Tensor,
    w_np: np.ndarray,
    reset_np: np.ndarray,
    head_fisher: torch.Tensor,
    dyn_cfg: dict,
    bij_lut,
) -> torch.Tensor:
    if not bool(dyn_cfg.get("enabled", False)):
        Tw = h_static.shape[0]
        V = Wh0.shape[0]
        Wh0_t = Wh0.float().t()
        out = torch.empty((Tw, V), dtype=torch.float32, device=h_static.device)
        for a in range(0, Tw, 4096):
            out[a:a + 4096] = h_static[a:a + 4096].float() @ Wh0_t
        return out
    lr_mlp = float(dyn_cfg.get("lr_mlp", 0.0))
    last_blk = mdl.layers[-1] if len(mdl.layers) > 0 else None
    if lr_mlp > 0.0 and last_blk is not None and last_blk.mlp_dim > 0 and x_mid is not None:
        return M.dyn_logits_zerostale_wdown_3ts(
            Wh0, h_static, x_mid, act_last,
            last_blk.w_down.weight, last_blk.post_mlp_layernorm, mdl.norm, float(mdl.c["eps"]),
            ids_1d, w_tgt, w_np, reset_np, head_fisher, dyn_cfg, bij_lut=bij_lut,
        )
    return M.dyn_logits_from_h_static(
        Wh0, h_static, ids_1d, w_tgt, w_np, reset_np, head_fisher, dyn_cfg, bij_lut=bij_lut
    )


def fit_and_calibrate(
    model: M.MHGAU,
    ctok: M.CopyTikTok,
    head_fisher: torch.Tensor,
    toks,
    cats,
    offs: np.ndarray,
    tagger,
    holdout_docs: list,
    holdout_texts: list,
    span_mask_fn,
    seq_len: int,
    dyn_chunk: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    seed: int,
    out_dir: str,
    enable_dyn: bool = True,
    enable_rendercopy: bool = True,
    extra_member_inputs: list = None,
    smoke_mode: bool = False,
):
    """Out-of-sample 4-stage Wolpert calibration on `holdout_docs` (`ptr_fit` -> `cal_val`).

    `extra_member_inputs`: optional list of `(mdl_m, head_fisher_m)` for multi-member probability-space ensembles.
    Returns `(head, chosen_dyn_cfg, chosen_extra_dyn_cfgs, chosen_ens_weights, chosen_rc_net, info)`.
    """
    t0 = time.perf_counter()
    dim = int(model.c["hidden"])
    T = int(seq_len)
    eos_id = int(model.c["eos_id"])
    ln2 = math.log(2.0)
    extra_in = list(extra_member_inputs) if extra_member_inputs else []

    canon_t, emissions_t, flags_t = build_gutter_tables(ctok, tagger.canon_lut)
    head = SessionPointer(dim, canon_t, emissions_t, flags_t, use_gutter_skip=True).to(device)
    if use_ddp and world > 1:
        for p in head.parameters():
            dist.broadcast(p.data, src=0)

    static_cfg = {
        "name": "static",
        "enabled": False,
        "head_mode": "sph_multits",
        "chunk": int(dyn_chunk),
        "eta_ultra": 0.0,
        "eta_fast": 0.0,
        "eta_slow": 0.0,
        "lr_mlp": 0.0,
        "gamma_conj": 0.0,
        "gamma_neg": 1.0,
        "r0_pow": 1.0,
        "lr_head": 0.0,
    }
    w_helper = M._M(model, ctok, device, T, dyn_cfg=static_cfg, head_fisher=head_fisher)
    eot_id_h = int(w_helper.eot_id)
    tc_en = int(w_helper.tc_enter_id)
    tc_ex = int(w_helper.tc_leave_id)
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = M.rope_tables(T, r_dim, model.c["rope_theta"], device)
    Wh0 = model.lm_head.weight.detach().float()

    extra_ropes = []
    extra_Wh0s = []
    for mdl_m, _ in extra_in:
        rm_dim = int(mdl_m.c.get("rope_dim", mdl_m.c["head_dim"] // 2))
        extra_ropes.append(M.rope_tables(T, rm_dim, mdl_m.c["rope_theta"], device))
        extra_Wh0s.append(mdl_m.lm_head.weight.detach().float())

    n_hold = min(len(holdout_docs), len(holdout_texts))
    if n_hold >= 8:
        n_val = min(16, max(2, n_hold // 5))
        ptr_fit_local_idx = list(range(0, n_hold - n_val))
        cal_val_local_idx = list(range(n_hold - n_val, n_hold))
    elif n_hold >= 2:
        ptr_fit_local_idx = list(range(0, n_hold - 1))
        cal_val_local_idx = [n_hold - 1]
    else:
        ptr_fit_local_idx = list(range(n_hold))
        cal_val_local_idx = list(range(n_hold))

    def _build_cached_windows(local_indices: list):
        specs = []
        doc_bytes_np = np.zeros((max(1, n_hold),), dtype=np.float64)
        min_toks = max(32, min(64, int(dyn_chunk)))
        for li in local_indices:
            text = holdout_texts[li]
            if not text:
                continue
            if smoke_mode and len(text) > T * 16:
                text = text[: T * 16]
            ids_list = w_helper.tokenize(text)
            if len(ids_list) <= min_toks:
                continue
            a_mask, a_bytes = span_mask_fn(text, w_helper)
            if a_bytes <= 0 or a_mask is None:
                continue
            doc_bytes_np[li] = float(a_bytes)
            for sf, win_ids_list, win_mask_np in _iter_bpb_windows(ids_list, a_mask, T, w_helper.bos_id):
                specs.append({
                    "li": li,
                    "a_bytes": float(a_bytes),
                    "sf": sf,
                    "win_ids_list": win_ids_list,
                    "win_mask_np": win_mask_np,
                })

        my_specs = _lpt_shard_specs(specs, rank, world)
        wins = []
        has_last_mlp = len(model.layers) > 0 and model.layers[-1].mlp_dim > 0 and enable_dyn
        with torch.no_grad():
            for sp in my_specs:
                win_ids_list = sp["win_ids_list"]
                win_mask_np = sp["win_mask_np"]
                sf = sp["sf"]
                Tw = len(win_ids_list)
                ids_2d = torch.tensor([win_ids_list], dtype=torch.long, device=device)
                cu_r, _, pos_r, dk_r = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
                cos_r = rope_cos.index_select(0, pos_r)
                sin_r = rope_sin.index_select(0, pos_r)
                ids_1d = ids_2d.reshape(-1)
                lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
                sink_r = (~dk_r) | (ids_1d == eot_id_h) if eot_id_h >= 0 else (~dk_r)
                if has_last_mlp:
                    h_static, x_mid, act_last, h_mid = model.hidden(
                        ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, Tw),
                        log_pos=lp_r, sink_local=sink_r, return_last_mlp_feats=True, return_mid=True,
                    )
                    h_static = h_static.detach()
                    x_mid = x_mid.detach() if x_mid is not None else None
                    act_last = act_last.detach() if act_last is not None else None
                    h_mid = h_mid.detach() if h_mid is not None else None
                else:
                    h_static, h_mid = model.hidden(
                        ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, Tw),
                        log_pos=lp_r, sink_local=sink_r, return_mid=True,
                    )
                    h_static = h_static.detach()
                    h_mid = h_mid.detach() if h_mid is not None else None
                    x_mid = act_last = None

                extra_feats = []
                for (mdl_m, _), (rcos_m, rsin_m) in zip(extra_in, extra_ropes):
                    has_mlp_m = len(mdl_m.layers) > 0 and mdl_m.layers[-1].mlp_dim > 0 and enable_dyn
                    if has_mlp_m:
                        hm, xmm, actm = mdl_m.hidden(
                            ids_1d, rcos_m.index_select(0, pos_r), rsin_m.index_select(0, pos_r),
                            dk_r, cu_r, max(1, Tw), log_pos=lp_r, sink_local=sink_r, return_last_mlp_feats=True,
                        )
                        extra_feats.append((
                            hm.detach(),
                            xmm.detach() if xmm is not None else None,
                            actm.detach() if actm is not None else None,
                        ))
                    else:
                        hm = mdl_m.hidden(
                            ids_1d, rcos_m.index_select(0, pos_r), rsin_m.index_select(0, pos_r),
                            dk_r, cu_r, max(1, Tw), log_pos=lp_r, sink_local=sink_r,
                        )
                        extra_feats.append((hm.detach(), None, None))

                w_np, reset_np = M.compute_causal_role_and_reset(win_ids_list, w_helper._role_tbl)
                w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
                sel_mask = torch.from_numpy(win_mask_np[sf:Tw]).to(device=device, dtype=torch.bool)
                all_ix = call_positions(ids_1d[:-1], tc_en, tc_ex, eot_id_h)
                if all_ix.numel() == 0:
                    all_ix = torch.nonzero(
                        torch.from_numpy(win_mask_np[1:]).to(device=device, dtype=torch.bool), as_tuple=False
                    ).flatten()
                wins.append({
                    "li": sp["li"],
                    "a_bytes": sp["a_bytes"],
                    "sf": sf,
                    "ids_list": win_ids_list,
                    "win_mask_np": win_mask_np,
                    "ids_1d": ids_1d,
                    "dk_r": dk_r,
                    "sel_mask": sel_mask,
                    "h_static": h_static,
                    "h_mid": h_mid,
                    "x_mid": x_mid,
                    "act_last": act_last,
                    "extra_feats": extra_feats,
                    "w_tgt": w_tgt,
                    "w_np": w_np,
                    "reset_np": reset_np,
                    "qi": all_ix,
                })
        return wins, torch.from_numpy(doc_bytes_np).to(device=device, dtype=torch.float64)

    fit_wins, fit_doc_bytes = _build_cached_windows(ptr_fit_local_idx)
    val_wins, val_doc_bytes = _build_cached_windows(cal_val_local_idx)

    # ---- Step 1: Select best ZeroStale-Wdown+3TS / 3TS preset per member on `ptr_fit` ----
    candidates = [
        static_cfg,
        {"name": "3ts_256_bal_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "lr_mlp": 0.0, "eta_ultra": 0.26, "eta_fast": 0.36, "eta_slow": 0.15, "dec_ultra": 0.42, "dec_fast": 0.12, "dec_slow": 0.010, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "3ts_128_mid_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 128, "lr_mlp": 0.0, "eta_ultra": 0.34, "eta_fast": 0.34, "eta_slow": 0.14, "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "3ts_128_mid_tilt_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 128, "lr_mlp": 0.0, "eta_ultra": 0.34, "eta_fast": 0.34, "eta_slow": 0.14, "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 0.72, "r0_pow": 0.90},
        {"name": "zs_wdown_256_lo", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "lr_mlp": 2.2e-4, "dec_mlp": 0.06, "max_rel_mlp": 0.07, "eta_ultra": 0.24, "eta_fast": 0.32, "eta_slow": 0.14, "dec_ultra": 0.42, "dec_fast": 0.12, "dec_slow": 0.010, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "zs_wdown_256_hi", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "lr_mlp": 4.5e-4, "dec_mlp": 0.06, "max_rel_mlp": 0.09, "eta_ultra": 0.26, "eta_fast": 0.35, "eta_slow": 0.15, "dec_ultra": 0.42, "dec_fast": 0.12, "dec_slow": 0.010, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "zs_wdown_256_tilt", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "lr_mlp": 3.5e-4, "dec_mlp": 0.06, "max_rel_mlp": 0.08, "eta_ultra": 0.26, "eta_fast": 0.35, "eta_slow": 0.15, "dec_ultra": 0.42, "dec_fast": 0.12, "dec_slow": 0.010, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 0.76, "r0_pow": 0.92},
    ]
    if smoke_mode:
        candidates = [candidates[0], candidates[1], candidates[4]]
    if not enable_dyn:
        candidates = [static_cfg]

    def _select_dyn_for_member(mdl_m: M.MHGAU, Wh0_m: torch.Tensor, hf_m: torch.Tensor, feat_getter):
        n_cand = len(candidates)
        n_fit_docs = max(1, n_hold)
        m_bits = torch.zeros((n_cand, n_fit_docs), dtype=torch.float64, device=device)
        with torch.no_grad():
            for c_idx, c_cfg in enumerate(candidates):
                for w in fit_wins:
                    hm, xmm, actm = feat_getter(w)
                    logits = _eval_member_window_logits(
                        mdl_m, Wh0_m, hm, xmm, actm, w["ids_1d"], w["w_tgt"], w["w_np"], w["reset_np"],
                        hf_m, c_cfg, w_helper._bij_lut,
                    )
                    Tw = w["ids_1d"].shape[0]
                    sf = w["sf"]
                    nll_bits = F.cross_entropy(logits[sf - 1:Tw - 1], w["ids_1d"][sf:Tw], reduction="none") / ln2
                    m_bits[c_idx, w["li"]] += float(nll_bits[w["sel_mask"]].double().sum().item())
                    del logits
        if use_ddp and world > 1:
            dist.all_reduce(m_bits, op=dist.ReduceOp.SUM)
        valid_f = fit_doc_bytes > 0
        best_c = dict(static_cfg)
        scores_d = {}
        if enable_dyn and int(valid_f.sum().item()) > 0 and n_cand > 1:
            tot_b = float(fit_doc_bytes[valid_f].sum().item())
            c_bpb = (m_bits[:, valid_f].sum(dim=1) / max(1.0, tot_b)).cpu().tolist()
            per_d = (m_bits[:, valid_f] / fit_doc_bytes[valid_f].unsqueeze(0)).cpu().numpy()
            scores_d = {str(c.get("name", i)): round(c_bpb[i], 6) for i, c in enumerate(candidates)}
            best_i, best_g = 0, 0.0
            for ci in range(1, n_cand):
                g = c_bpb[0] - c_bpb[ci]
                wr = float(np.mean(per_d[ci] < per_d[0] - 1e-6))
                if g >= 0.00015 and wr >= 0.55 and g > best_g:
                    best_i, best_g = ci, g
            if best_i > 0:
                best_c = dict(candidates[best_i])
                for k_lr in ("eta_ultra", "eta_fast", "eta_slow", "lr_head", "lr_mlp"):
                    if k_lr in best_c and float(best_c[k_lr]) > 0.0:
                        best_c[k_lr] = round(float(best_c[k_lr]) * 0.94, 7)
        return best_c, scores_d

    best_dyn_cfg, cand_scores = _select_dyn_for_member(
        model, Wh0, head_fisher, lambda w: (w["h_static"], w["x_mid"], w["act_last"])
    )
    best_extra_dyn_cfgs = []
    extra_cand_scores = []
    for m_i, (mdl_m, hf_m) in enumerate(extra_in):
        bc_m, sc_m = _select_dyn_for_member(
            mdl_m, extra_Wh0s[m_i], hf_m, lambda w, idx=m_i: w["extra_feats"][idx]
        )
        best_extra_dyn_cfgs.append(bc_m)
        extra_cand_scores.append(sc_m)

    # Optional: calibrate probability-space ensemble weights on `fit_wins` if `extra_in` is non-empty
    n_mem = 1 + len(extra_in)
    chosen_ens_weights = [1.0 / float(n_mem)] * n_mem
    if n_mem == 2:
        grid_w = [[0.50, 0.50], [0.55, 0.45], [0.60, 0.40], [0.45, 0.55], [0.65, 0.35]]
        gw_bits = torch.zeros((len(grid_w),), dtype=torch.float64, device=device)
        with torch.no_grad():
            for w in fit_wins:
                Tw = w["ids_1d"].shape[0]
                sf = w["sf"]
                sel = w["sel_mask"]
                tgt_f = w["ids_1d"][sf:Tw][sel]
                l0 = _eval_member_window_logits(
                    model, Wh0, w["h_static"], w["x_mid"], w["act_last"],
                    w["ids_1d"], w["w_tgt"], w["w_np"], w["reset_np"],
                    head_fisher, best_dyn_cfg, w_helper._bij_lut,
                )[sf - 1:Tw - 1][sel]
                hm1, xm1, act1 = w["extra_feats"][0]
                l1 = _eval_member_window_logits(
                    extra_in[0][0], extra_Wh0s[0], hm1, xm1, act1,
                    w["ids_1d"], w["w_tgt"], w["w_np"], w["reset_np"],
                    extra_in[0][1], best_extra_dyn_cfgs[0], w_helper._bij_lut,
                )[sf - 1:Tw - 1][sel]
                lp0 = F.log_softmax(l0, dim=-1).gather(1, tgt_f[:, None])[:, 0]
                lp1 = F.log_softmax(l1, dim=-1).gather(1, tgt_f[:, None])[:, 0]
                for gi, (w0, w1) in enumerate(grid_w):
                    lp_mix = torch.logaddexp(lp0 + math.log(w0), lp1 + math.log(w1))
                    gw_bits[gi] += float((-lp_mix / ln2).double().sum().item())
                del l0, l1
        if use_ddp and world > 1:
            dist.all_reduce(gw_bits, op=dist.ReduceOp.SUM)
        best_gi = int(torch.argmin(gw_bits).item())
        chosen_ens_weights = list(grid_w[best_gi])

    ens_log_w = [math.log(max(1e-6, w) / sum(chosen_ens_weights)) for w in chosen_ens_weights]

    def _combined_window_logits(w: dict, use_dyn: bool) -> torch.Tensor:
        d0 = best_dyn_cfg if use_dyn else static_cfg
        out = _eval_member_window_logits(
            model, Wh0, w["h_static"], w["x_mid"], w["act_last"],
            w["ids_1d"], w["w_tgt"], w["w_np"], w["reset_np"],
            head_fisher, d0, w_helper._bij_lut,
        )
        if not extra_in:
            return out
        lp_acc = F.log_softmax(out, dim=-1) + ens_log_w[0]
        for m_i, (mdl_m, hf_m) in enumerate(extra_in):
            hm, xmm, actm = w["extra_feats"][m_i]
            dm = best_extra_dyn_cfgs[m_i] if use_dyn else static_cfg
            out_m = _eval_member_window_logits(
                mdl_m, extra_Wh0s[m_i], hm, xmm, actm,
                w["ids_1d"], w["w_tgt"], w["w_np"], w["reset_np"],
                hf_m, dm, w_helper._bij_lut,
            )
            lp_acc = torch.logaddexp(lp_acc, F.log_softmax(out_m, dim=-1) + ens_log_w[m_i + 1])
            del out_m
        del out
        return lp_acc

    use_cand_dyn = bool(best_dyn_cfg.get("enabled", False)) or any(
        bool(dc.get("enabled", False)) for dc in best_extra_dyn_cfgs
    )

    # Pre-cache compact `qi` logits (`FP32`) on `fit_wins` for exact Phase-B out-of-sample pointer stacking!
    cache_dt = torch.float32
    with torch.no_grad():
        for w in fit_wins:
            qi = w["qi"]
            if qi.numel() == 0:
                w["lm_dyn_qi"] = None
                w["lm_stat_qi"] = None
                continue
            if extra_in:
                stat_l = _combined_window_logits(w, use_dyn=False)
                w["lm_stat_qi"] = stat_l.index_select(0, qi).to(cache_dt)
                del stat_l
            else:
                w["lm_stat_qi"] = None
            if use_cand_dyn:
                full_l = _combined_window_logits(w, use_dyn=True)
                w["lm_dyn_qi"] = full_l.index_select(0, qi).to(cache_dt)
                del full_l
            else:
                w["lm_dyn_qi"] = None

    # ---- Step 2: Fit 4-Emission GutterSessionPointer (Phase A diverse warmup + Phase B out-of-sample Wolpert fit) ----
    optim = torch.optim.AdamW(
        head.parameters(), lr=2e-3, weight_decay=5e-3, fused=(device.type == "cuda")
    )
    rng = np.random.default_rng((int(seed), 4321, int(rank)))
    hold_set = set(int(x) for x in holdout_docs)
    train_docs = np.asarray(sorted(set(range(len(offs))) - hold_set), dtype=np.int64)
    if len(train_docs) == 0:
        train_docs = np.arange(len(offs), dtype=np.int64)

    n_phase_a = 4 if smoke_mode else 96
    head.train()
    for it in range(n_phase_a):
        doc = int(rng.choice(train_docs))
        lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
        if hi - lo > T:
            lo += int(rng.integers(hi - lo - T + 1))
            hi = lo + T
        if hi - lo < 2:
            lo, hi = int(offs[0, 0]), min(int(offs[0, 1]), int(offs[0, 0]) + T)
        ids_a = torch.from_numpy(np.array(toks[lo:hi], dtype=np.int64)).to(device)
        tags = np.array(cats[lo + 1:hi])
        qi_np = np.flatnonzero((tags == 6) | (tags == 7))
        if len(qi_np) == 0:
            qi_np = np.arange(max(1, len(ids_a) - 1))
        with torch.no_grad():
            cu_a, _, pos_a, dk_a = M.doc_boundaries_and_pos(ids_a[None], eos_id=eos_id)
            lp_a = torch.log1p(pos_a.float() * (1.0 / 16.0))
            sk_a = (~dk_a) | (ids_a == eot_id_h) if eot_id_h >= 0 else (~dk_a)
            h_a, hm_a = model.hidden(
                ids_a, rope_cos[pos_a], rope_sin[pos_a], dk_a, cu_a, len(ids_a),
                log_pos=lp_a, sink_local=sk_a, return_mid=True,
            )
            h_a = h_a.detach()
            hm_a = hm_a.detach() if hm_a is not None else None
        for _ in range(3):
            ix = torch.tensor(rng.choice(qi_np, size=128, replace=len(qi_np) < 128), device=device, dtype=torch.long)
            lm_a = h_a.index_select(0, ix).float() @ Wh0.t()
            tgt_a = ids_a.index_select(0, ix + 1)
            state_a = head.prepare(ids_a, h_a, doc_keep=dk_a, eos_id=eos_id, h_mid=hm_a)
            nll, _ = head(ids_a, h_a, ix, lm_a, state_a, tgt_a)
            optim.zero_grad(set_to_none=True)
            nll.mean().backward()
            if use_ddp and world > 1:
                grad = torch.cat([p.grad.flatten() for p in head.parameters()])
                dist.all_reduce(grad, op=dist.ReduceOp.AVG)
                for p, g in zip(head.parameters(), grad.split([p.numel() for p in head.parameters()])):
                    p.grad.copy_(g.view_as(p))
            torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
            optim.step()
        if it == 64:
            optim.param_groups[0]["lr"] = 1.0e-3

    def _run_phase_b(target_head: SessionPointer, use_dyn_lm: bool, n_steps: int, lr_hi: float = 8e-4, lr_lo: float = 2.5e-4):
        valid_w = [w for w in fit_wins if w["qi"].numel() > 0]
        has_local = 1 if len(valid_w) > 0 else 0
        min_has = torch.tensor([has_local], dtype=torch.long, device=device)
        if use_ddp and world > 1:
            dist.all_reduce(min_has, op=dist.ReduceOp.MIN)
        if int(min_has.item()) == 0:
            return
        opt_b = torch.optim.AdamW(target_head.parameters(), lr=lr_hi, weight_decay=5e-3, fused=(device.type == "cuda"))
        target_head.train()
        for it_b in range(n_steps):
            if it_b == n_steps // 2:
                opt_b.param_groups[0]["lr"] = lr_lo
            w = valid_w[int(rng.integers(len(valid_w)))]
            ids_b = w["ids_1d"]
            h_b = w["h_static"]
            hm_b = w["h_mid"]
            dk_b = w["dk_r"]
            qi_b = w["qi"]
            for _ in range(2):
                sel_k = rng.choice(qi_b.numel(), size=128, replace=qi_b.numel() < 128)
                sel_k_t = torch.tensor(sel_k, device=device, dtype=torch.long)
                ix = qi_b.index_select(0, sel_k_t)
                if use_dyn_lm and w["lm_dyn_qi"] is not None:
                    lm_b = w["lm_dyn_qi"].index_select(0, sel_k_t).float()
                elif w["lm_stat_qi"] is not None:
                    lm_b = w["lm_stat_qi"].index_select(0, sel_k_t).float()
                else:
                    lm_b = h_b.index_select(0, ix).float() @ Wh0.t()
                tgt_b = ids_b.index_select(0, ix + 1)
                state_b = target_head.prepare(ids_b, h_b, doc_keep=dk_b, eos_id=eos_id, h_mid=hm_b)
                nll, _ = target_head(ids_b, h_b, ix, lm_b, state_b, tgt_b)
                opt_b.zero_grad(set_to_none=True)
                nll.mean().backward()
                if use_ddp and world > 1:
                    grad = torch.cat([p.grad.flatten() for p in target_head.parameters()])
                    dist.all_reduce(grad, op=dist.ReduceOp.AVG)
                    for p, g in zip(target_head.parameters(), grad.split([p.numel() for p in target_head.parameters()])):
                        p.grad.copy_(g.view_as(p))
                torch.nn.utils.clip_grad_norm_(target_head.parameters(), 2.0)
                opt_b.step()
        target_head.eval()

    pre_phase_b_sd = {k: v.detach().clone() for k, v in head.state_dict().items()}
    n_phase_b = 2 if smoke_mode else 64
    _run_phase_b(head, use_dyn_lm=use_cand_dyn, n_steps=n_phase_b)
    head.eval()

    # ---- Step 3: Fit `UnixRenderCopy` (`R.Bonus`, 593 params) out-of-sample on post-Pointer `fit_wins` ----
    rc_net = R.Bonus().to(device)
    if use_ddp and world > 1:
        for p in rc_net.parameters():
            dist.broadcast(p.data, src=0)

    def _fit_rendercopy_on_fit_wins(target_rc: R.Bonus, target_head: SessionPointer, use_dyn_lm: bool) -> bool:
        if not enable_rendercopy:
            return False
        rc_feats, rc_lls, rc_hits = [], [], []
        with torch.no_grad():
            for w in fit_wins:
                ids_list = w["ids_list"]
                Tw = len(ids_list)
                sf = w["sf"]
                pos_np, cc_np, ff_np = R.candidates(ids_list, ctok)
                if len(pos_np) == 0:
                    continue
                # Train strictly on non-overlapping scored tool-arg positions `pos + 1 >= sf` with `win_mask_np[pos + 1]`
                valid_q = (pos_np >= max(0, sf - 1)) & (pos_np < Tw - 1)
                if not bool(valid_q.any()):
                    continue
                pos_sub = pos_np[valid_q]
                scored_q = w["win_mask_np"][pos_sub + 1]
                if bool(scored_q.any()):
                    pos_sub = pos_sub[scored_q]
                    cc_sub = cc_np[valid_q][scored_q]
                    ff_sub = ff_np[valid_q][scored_q]
                else:
                    cc_sub = cc_np[valid_q]
                    ff_sub = ff_np[valid_q]
                if len(pos_sub) == 0:
                    continue
                base_l = _combined_window_logits(w, use_dyn=use_dyn_lm)
                ptr_l = _eval_pointer_on_window(
                    target_head, w["ids_1d"], w["h_static"], w["h_mid"], w["dk_r"], base_l, tc_en, tc_ex, eot_id_h, eos_id
                )
                del base_l
                z_t = torch.as_tensor(pos_sub, device=device, dtype=torch.long)
                c_t = torch.as_tensor(cc_sub, device=device, dtype=torch.long)
                f_t = torch.as_tensor(ff_sub, device=device, dtype=torch.float32)
                tgt_t = w["ids_1d"].index_select(0, z_t + 1)
                rows_l = ptr_l.index_select(0, z_t)
                del ptr_l
                f_enr, lse, _ = R.enrich(rows_l, c_t, f_t)
                ll_t = rows_l.gather(1, tgt_t[:, None]).squeeze(1) - lse.squeeze(1)
                hit_t = c_t == tgt_t[:, None]
                rc_feats.append(f_enr.detach())
                rc_lls.append(ll_t.detach())
                rc_hits.append(hit_t.detach())

        local_q = sum(int(x.shape[0]) for x in rc_feats)
        tot_q_t = torch.tensor([local_q], dtype=torch.long, device=device)
        if use_ddp and world > 1:
            dist.all_reduce(tot_q_t, op=dist.ReduceOp.SUM)
        if int(tot_q_t.item()) < 32:
            return False

        if local_q > 0:
            F_all = torch.cat(rc_feats, dim=0)
            LL_all = torch.cat(rc_lls, dim=0)
            H_all = torch.cat(rc_hits, dim=0)
        else:
            F_all = LL_all = H_all = None

        opt_rc = torch.optim.AdamW(target_rc.parameters(), lr=3e-3, weight_decay=1e-2, fused=(device.type == "cuda"))
        n_rc_steps = 8 if smoke_mode else 180
        target_rc.train()
        for it_r in range(n_rc_steps):
            if it_r == (2 * n_rc_steps) // 3:
                opt_rc.param_groups[0]["lr"] = 1e-3
            opt_rc.zero_grad(set_to_none=True)
            if F_all is not None and F_all.shape[0] > 0:
                if F_all.shape[0] > 4096:
                    idx_r = torch.randint(0, F_all.shape[0], (4096,), device=device)
                    loss_r = R.exact_nll_delta(target_rc, F_all[idx_r], LL_all[idx_r], H_all[idx_r]).mean()
                else:
                    loss_r = R.exact_nll_delta(target_rc, F_all, LL_all, H_all).mean()
                w_scale = float(local_q) / float(max(1, int(tot_q_t.item())))
                (loss_r * w_scale).backward()
            else:
                dummy = sum(p.sum() * 0.0 for p in target_rc.parameters())
                dummy.backward()
            if use_ddp and world > 1:
                grad = torch.cat([p.grad.flatten() for p in target_rc.parameters()])
                dist.all_reduce(grad, op=dist.ReduceOp.SUM)
                for p, g in zip(target_rc.parameters(), grad.split([p.numel() for p in target_rc.parameters()])):
                    p.grad.copy_(g.view_as(p))
            torch.nn.utils.clip_grad_norm_(target_rc.parameters(), 2.0)
            opt_rc.step()
        target_rc.eval()
        return True

    rc_trained = _fit_rendercopy_on_fit_wins(rc_net, head, use_dyn_lm=use_cand_dyn)

    # ---- Step 4: Leak-free 6-arm evaluation & monotonic safety gate on untouched `cal_val` windows ----
    # Arms: [0: static, 1: dyn, 2: static+ptr, 3: dyn+ptr, 4: static+ptr+rc, 5: dyn+ptr+rc]
    val_bits = torch.zeros((6,), dtype=torch.float64, device=device)
    with torch.no_grad():
        for w in val_wins:
            ids_v = w["ids_1d"]
            ids_list_v = w["ids_list"]
            h_v = w["h_static"]
            hm_v = w["h_mid"]
            dk_v = w["dk_r"]
            sf = w["sf"]
            Tw = ids_v.shape[0]
            sel = w["sel_mask"]
            tgt_v = ids_v[sf:Tw]

            stat_l = _combined_window_logits(w, use_dyn=False)
            b0 = F.cross_entropy(stat_l[sf - 1:Tw - 1], tgt_v, reduction="none") / ln2
            val_bits[0] += float(b0[sel].double().sum().item())

            stat_ptr_l = _eval_pointer_on_window(head, ids_v, h_v, hm_v, dk_v, stat_l, tc_en, tc_ex, eot_id_h, eos_id)
            b2 = F.cross_entropy(stat_ptr_l[sf - 1:Tw - 1], tgt_v, reduction="none") / ln2
            val_bits[2] += float(b2[sel].double().sum().item())

            if rc_trained:
                stat_rc_l = R.apply_bonus(ids_list_v, ctok, stat_ptr_l, rc_net)
                b4 = F.cross_entropy(stat_rc_l[sf - 1:Tw - 1], tgt_v, reduction="none") / ln2
                val_bits[4] += float(b4[sel].double().sum().item())
                del stat_rc_l
            else:
                val_bits[4] += float(b2[sel].double().sum().item())
            del stat_l, stat_ptr_l

            if use_cand_dyn:
                dyn_l = _combined_window_logits(w, use_dyn=True)
                b1 = F.cross_entropy(dyn_l[sf - 1:Tw - 1], tgt_v, reduction="none") / ln2
                val_bits[1] += float(b1[sel].double().sum().item())

                dyn_ptr_l = _eval_pointer_on_window(head, ids_v, h_v, hm_v, dk_v, dyn_l, tc_en, tc_ex, eot_id_h, eos_id)
                b3 = F.cross_entropy(dyn_ptr_l[sf - 1:Tw - 1], tgt_v, reduction="none") / ln2
                val_bits[3] += float(b3[sel].double().sum().item())

                if rc_trained:
                    dyn_rc_l = R.apply_bonus(ids_list_v, ctok, dyn_ptr_l, rc_net)
                    b5 = F.cross_entropy(dyn_rc_l[sf - 1:Tw - 1], tgt_v, reduction="none") / ln2
                    val_bits[5] += float(b5[sel].double().sum().item())
                    del dyn_rc_l
                else:
                    val_bits[5] += float(b3[sel].double().sum().item())
                del dyn_l, dyn_ptr_l
            else:
                val_bits[1] += float(b0[sel].double().sum().item())
                val_bits[3] += float(b2[sel].double().sum().item())
                val_bits[5] += val_bits[4] - val_bits[4] + float((b4 if rc_trained else b2)[sel].double().sum().item())

    if use_ddp and world > 1:
        dist.all_reduce(val_bits, op=dist.ReduceOp.SUM)

    tot_val_bytes = float(val_doc_bytes.sum().item())
    if tot_val_bytes > 0:
        arm_bpb = (val_bits / tot_val_bytes).cpu().tolist()
    else:
        arm_bpb = [0.0] * 6

    extra_m_tuples_dyn = [
        (mdl_m, extra_ropes[i], best_extra_dyn_cfgs[i], hf_m) for i, (mdl_m, hf_m) in enumerate(extra_in)
    ]
    extra_m_tuples_stat = [
        (mdl_m, extra_ropes[i], static_cfg, hf_m) for i, (mdl_m, hf_m) in enumerate(extra_in)
    ]

    cau_diff_dyn = verify_stack_causality(
        model, ctok, device, T, best_dyn_cfg, head_fisher, head,
        rendercopy_net=None, extra_members=extra_m_tuples_dyn, ens_weights=chosen_ens_weights,
    )
    cau_dyn_ok = math.isfinite(cau_diff_dyn) and (cau_diff_dyn <= 1e-4)

    if use_cand_dyn and cau_dyn_ok and (tot_val_bytes <= 0 or arm_bpb[3] <= arm_bpb[2] - 0.00005):
        chosen_dyn_cfg = best_dyn_cfg
        chosen_extra_dyn_cfgs = best_extra_dyn_cfgs
        extra_tuples_active = extra_m_tuples_dyn
        base_ptr_bpb = arm_bpb[3]
        rc_cand_bpb = arm_bpb[5]
        status = f"stacked_dyn_ptr:{best_dyn_cfg.get('name', 'dyn')}"
    else:
        chosen_dyn_cfg = static_cfg
        chosen_extra_dyn_cfgs = [dict(static_cfg) for _ in extra_in]
        extra_tuples_active = extra_m_tuples_stat
        if use_cand_dyn:
            head.load_state_dict(pre_phase_b_sd)
            _run_phase_b(head, use_dyn_lm=False, n_steps=n_phase_b)
            if rc_trained:
                rc_net = R.Bonus().to(device)
                if use_ddp and world > 1:
                    for p in rc_net.parameters():
                        dist.broadcast(p.data, src=0)
                rc_trained = _fit_rendercopy_on_fit_wins(rc_net, head, use_dyn_lm=False)
        base_ptr_bpb = arm_bpb[2]
        rc_cand_bpb = arm_bpb[4]
        status = "static_ptr" if cau_dyn_ok else f"fallback_static_cau:{cau_diff_dyn:.2e}"

    chosen_rc_net = None
    cau_diff = verify_stack_causality(
        model, ctok, device, T, chosen_dyn_cfg, head_fisher, head,
        rendercopy_net=None, extra_members=extra_tuples_active, ens_weights=chosen_ens_weights,
    )
    if rc_trained and ( (tot_val_bytes <= 0 and smoke_mode) or (rc_cand_bpb <= base_ptr_bpb - 0.00004) ):
        cau_rc = verify_stack_causality(
            model, ctok, device, T, chosen_dyn_cfg, head_fisher, head,
            rendercopy_net=rc_net, extra_members=extra_tuples_active, ens_weights=chosen_ens_weights,
        )
        if math.isfinite(cau_rc) and cau_rc <= 1e-4:
            chosen_rc_net = rc_net
            cau_diff = cau_rc
            status = status + "+rendercopy"

    del fit_wins, val_wins, pre_phase_b_sd
    if rank == 0:
        os.makedirs(out_dir, exist_ok=True)
        torch.save(head.state_dict(), os.path.join(out_dir, "pointer.pt"))
        rc_path = os.path.join(out_dir, "rendercopy.pt")
        if chosen_rc_net is not None:
            torch.save(chosen_rc_net.state_dict(), rc_path)
        elif os.path.isfile(rc_path):
            os.remove(rc_path)

    cal_s = round(time.perf_counter() - t0, 2)
    info = {
        "status": status,
        "cal_s": cal_s,
        "causal_max_diff": float(cau_diff),
        "n_ptr_fit_docs": len(ptr_fit_local_idx),
        "n_cal_val_docs": len(cal_val_local_idx),
        "cal_val_bytes": int(round(tot_val_bytes)),
        "ens_members": n_mem,
        "ens_weights": [round(w, 4) for w in chosen_ens_weights],
        "rendercopy_enabled": chosen_rc_net is not None,
        "ablation_cal_val": {
            "trunk_static_bpb": round(arm_bpb[0], 6),
            "trunk_dyn_bpb": round(arm_bpb[1], 6),
            "static_plus_pointer_bpb": round(arm_bpb[2], 6),
            "dyn_plus_pointer_bpb": round(arm_bpb[3], 6),
            "static_ptr_rendercopy_bpb": round(arm_bpb[4], 6),
            "dyn_ptr_rendercopy_bpb": round(arm_bpb[5], 6),
            "pointer_gain_over_static": round(arm_bpb[0] - arm_bpb[2], 6),
            "dyn_gain_over_static": round(arm_bpb[0] - arm_bpb[1], 6),
            "dyn_gain_on_top_of_pointer": round(arm_bpb[2] - arm_bpb[3], 6),
            "rendercopy_gain_on_top": round(base_ptr_bpb - rc_cand_bpb, 6),
            "total_stacked_gain_over_static": round(
                arm_bpb[0] - (rc_cand_bpb if chosen_rc_net is not None else base_ptr_bpb), 6
            ),
        },
        "fit_dyn_cand_scores": cand_scores,
        "extra_fit_dyn_cand_scores": extra_cand_scores,
    }
    if rank == 0:
        print(f"[stack_cal] status={status} cal_s={cal_s}s cau={cau_diff:.2e} ablation={info['ablation_cal_val']}", flush=True)
    return head, chosen_dyn_cfg, chosen_extra_dyn_cfgs, chosen_ens_weights, chosen_rc_net, info
