"""
Compile-away unseen-repo OOF FoldedPieceTau-{6,10} post-training calibration (`#2ce18e9`, `sr-46`).
Zero eval-time runtime cost (`0.000s`), `test_time_adaptation = False`, strictly `/data/train` only.
"""
from __future__ import annotations

import json
import math
import os
import re
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import data_prep as DP
import model as M


_CAL_ASST_RE = re.compile(r"<\|start_header_id\|>assistant<\|end_header_id\|>\n?(.*?<\|eot_id\|>)", re.S)
_CAL_THINK_RE = re.compile(r"<think>.*?</think>\n?", re.S)
_CAL_TOOL_RE = re.compile(r"<tool_call>.*?</tool_call>", re.S)
_CAL_ARGS_RE = re.compile(r"<tool_call>\n\{\"name\": \"[^\"]*\", \"arguments\": (.*?)\}\n</tool_call>", re.S)


def _cal_tool_args_spans(text: str) -> list[tuple[int, int]]:
    asst: list[tuple[int, int]] = []
    for m in _CAL_ASST_RE.finditer(text):
        a, b = m.span(1)
        t = _CAL_THINK_RE.match(text, a, b)
        if t:
            a = t.end()
        if b > a:
            asst.append((a, b))
    tc = [t.span() for a, b in asst for t in _CAL_TOOL_RE.finditer(text, a, b)]
    return [m.span(1) for a, b in tc for m in _CAL_ARGS_RE.finditer(text, a, b)]


def _cal_model_output_mask(offsets: np.ndarray, spans: list[tuple[int, int]]) -> np.ndarray:
    if not spans or offsets.shape[0] == 0:
        return np.zeros(offsets.shape[0], dtype=bool)
    starts = np.array([a for a, _ in spans], dtype=np.int64)
    ends = np.array([b for _, b in spans], dtype=np.int64)
    last = np.maximum(offsets[:, 1] - 1, offsets[:, 0])
    j = np.searchsorted(starts, last, side="right") - 1
    return (j >= 0) & (last < ends[np.clip(j, 0, None)]) & (offsets[:, 1] > offsets[:, 0])


def _cal_bpb_plan(n: int, L: int, bos_id: int | None, first_id: int) -> list[tuple[int, int, int, bool]]:
    S = max(1, L // 2)
    out: list[tuple[int, int, int, bool]] = []
    lo, prev = 0, 0
    while True:
        hi = min(n, lo + L)
        prepend = (bos_id is not None) and not (lo == 0 and first_id == bos_id)
        out.append((lo, hi, prev, prepend))
        if hi >= n:
            return out
        prev = hi
        lo += S


def _build_piece_class_partitions(ctok: M.CopyTikTok, stream) -> tuple[list[int], list[int]]:
    """Runtime-derived K=6 structural & K=10 <tool_args>-enrichment piece classes from /data/train (0 hardcoded IDs)."""
    V = int(ctok.vocab_size)
    tot_cnt = np.zeros(V, dtype=np.int64)
    arg_cnt = np.zeros(V, dtype=np.int64)
    if stream is not None and len(stream.toks) > 0 and len(stream.cats) > 0:
        n_scan = min(67_108_864, len(stream.toks[0]), len(stream.cats[0]))
        if n_scan > 0:
            seg = np.asarray(stream.toks[0][:n_scan], dtype=np.int64)
            c_seg = np.asarray(stream.cats[0][:n_scan], dtype=np.uint8)
            valid_m = (seg >= 0) & (seg < V)
            if np.any(valid_m):
                tot_cnt = np.bincount(seg[valid_m], minlength=V)
                arg_m = valid_m & ((c_seg == 6) | (c_seg == 7))
                if np.any(arg_m):
                    arg_cnt = np.bincount(seg[arg_m], minlength=V)

    nz = tot_cnt[tot_cnt > 0]
    q30 = float(np.quantile(nz, 0.30)) if len(nz) else 10.0
    q33 = float(np.quantile(nz, 0.33)) if len(nz) else 10.0
    q75 = float(np.quantile(nz, 0.75)) if len(nz) else 100.0
    base_rate = float(arg_cnt.sum()) / max(1.0, float(tot_cnt.sum()))
    arg_enrich = (arg_cnt.astype(np.float64) + 2.0 * base_rate) / (tot_cnt.astype(np.float64) + 2.0)

    special_ids = (
        set(int(x) for x in ctok.special_tokens.values())
        | set(int(x) for x in getattr(ctok, "system_bodies", {}).values())
        | {int(ctok.bos_id), int(ctok.eos_id)}
    )
    cls6 = [0] * V
    cls10 = [0] * V
    for v in range(V):
        b = ctok.pb[v]
        if v in special_ids:
            cls6[v] = 0
            cls10[v] = 0
        elif len(b) <= 1:
            cls6[v] = 1
            cls10[v] = 1
        else:
            has_ws_nl = (b[0] in (9, 10, 13, 32)) or (b"\n" in b)
            is_punct = all((c < 48 or (58 <= c <= 64) or (91 <= c <= 96) or c >= 123) for c in b)
            is_digits = all((48 <= c <= 57) for c in b)
            hi_arg = (base_rate > 1e-6) and (arg_enrich[v] >= 1.25 * base_rate)
            if is_punct:
                cls6[v] = 2
                cls10[v] = 2 if hi_arg else 3
            elif has_ws_nl:
                cls6[v] = 3 if tot_cnt[v] >= q75 else 4
                if is_digits:
                    cls10[v] = 4
                elif tot_cnt[v] >= q75:
                    cls10[v] = 5 if hi_arg else 6
                else:
                    cls10[v] = 7
            else:
                cls6[v] = 5 if tot_cnt[v] < q33 else 4
                if is_digits:
                    cls10[v] = 4
                elif tot_cnt[v] < q30:
                    cls10[v] = 9
                else:
                    cls10[v] = 8
    return cls6, cls10


def _select_unseen_repo_cal_docs(
    data_dir: str,
    tmp_store_dir: str | None,
    seed: int,
    is_cpu_only: bool,
) -> tuple[bool, str, list[tuple[str, int]], dict]:
    """Selects primary /data/train sessions strictly repo-disjoint from want_00.npy and partitions repos into
    4 repo-disjoint OOF fit folds (codes 0..3) + 2 repo-disjoint selection halves (codes 4..5)."""
    if not tmp_store_dir:
        return False, "no_tmp_store_dir", [], {}
    want_path = os.path.join(tmp_store_dir, "want_00.npy")
    offs_path = os.path.join(data_dir, "train", "offsets.npy")
    toks_path = os.path.join(data_dir, "train", "tokens.bin")
    if not (os.path.isfile(want_path) and os.path.isfile(offs_path) and os.path.isfile(toks_path)):
        return False, "missing_primary_store", [], {}

    trained_arr = np.load(want_path)
    trained_idx = set(int(x) for x in trained_arr.tolist())
    offs = np.load(offs_path, mmap_mode="r")
    n_primary = int(offs.shape[0])
    min_unseen = 12 if is_cpu_only else 64
    if n_primary - len(trained_idx) < min_unseen:
        return False, f"insufficient_unseen_sessions({n_primary - len(trained_idx)})", [], {}

    toks = np.memmap(toks_path, dtype=np.uint32, mode="r")
    dec = DP.SourceDecoder(DP.resolve_tokenizer_json(data_dir))
    trained_repos: set[int] = set()
    for i in trained_idx:
        if 0 <= i < n_primary:
            lo, hi = int(offs[i, 0]), int(offs[i, 1])
            if hi > lo:
                head, _, _ = dec.decode_body(toks, lo, min(hi, lo + 2560))
                rh = DP._extract_repo_hash_str(head)
                if rh != 0:
                    trained_repos.add(rh)

    rng = np.random.default_rng(20261204 + int(seed))
    order = rng.permutation(n_primary)
    target_docs = 8 if is_cpu_only else 160
    max_per_repo = 1 if is_cpu_only else 2
    max_src_len = 8500 if is_cpu_only else 1_000_000_000

    raw_docs: list[tuple[str, int]] = []
    repo_cnt: dict[int, int] = {}
    for idx in order:
        i = int(idx)
        if i in trained_idx:
            continue
        lo, hi = int(offs[i, 0]), int(offs[i, 1])
        slen = hi - lo
        if slen < 256 or slen > max_src_len:
            continue
        head, _, _ = dec.decode_body(toks, lo, min(hi, lo + 2560))
        rh = DP._extract_repo_hash_str(head)
        if rh == 0 or rh in trained_repos or repo_cnt.get(rh, 0) >= max_per_repo:
            continue
        body, has_bos, _ = dec.decode_body(toks, lo, hi)
        txt = ("<|begin_of_text|>" + body) if has_bos else body
        if '"arguments": ' not in txt or len(_cal_tool_args_spans(txt)) == 0:
            continue
        repo_cnt[rh] = repo_cnt.get(rh, 0) + 1
        raw_docs.append((txt, rh))
        if len(raw_docs) >= target_docs:
            break

    uniq_repos = list(repo_cnt.keys())
    min_repos = 6 if is_cpu_only else 16
    if len(uniq_repos) < min_repos:
        return False, f"insufficient_unseen_repos({len(uniq_repos)})", [], {}

    rng.shuffle(uniq_repos)
    n_fit_repos = max(4, min(len(uniq_repos) - 2, int(round(0.70 * len(uniq_repos)))))
    repo_to_split: dict[int, int] = {}
    for idx_r, rh in enumerate(uniq_repos[:n_fit_repos]):
        repo_to_split[rh] = idx_r % 4
    for idx_r, rh in enumerate(uniq_repos[n_fit_repos:]):
        repo_to_split[rh] = 4 + (idx_r % 2)

    payload = [(txt, repo_to_split[rh]) for txt, rh in raw_docs]
    payload.sort(key=lambda item: len(item[0]), reverse=True)
    stats = {
        "cal_docs": len(payload),
        "unseen_repos": len(uniq_repos),
        "fit_repos": n_fit_repos,
        "select_repos": len(uniq_repos) - n_fit_repos,
        "trained_repos": len(trained_repos),
    }
    return True, "ok", payload, stats


@torch.no_grad()
def _calibrate_folded_piece_tau(
    folded_sd: dict | None,
    model: M.Inkling2Mini,
    ctok: M.CopyTikTok,
    stream,
    tmp_store_dir: str | None,
    data_dir: str,
    mcfg: dict,
    seed: int,
    rank: int,
    world: int,
    use_ddp: bool,
    device: torch.device,
    t_proc0: float,
    hard_wall_s: float,
) -> dict:
    """Fits 4-fold unseen-repo OOF FoldedPieceTau-{6,10} on cal_fit repos, verifies post-BF16-cast split-half
    gains on disjoint cal_select repos, and folds scale_v into rank-0 folded_sd['lm_head.weight'] in-place."""
    t_cal0 = time.perf_counter()
    is_cpu_only = (device.type == "cpu")
    rem_wall = float(hard_wall_s - (t_cal0 - t_proc0))
    min_rem_s = 10.0 if is_cpu_only else 60.0
    can_run_local = int(rem_wall > min_rem_s)
    go_t = torch.tensor([can_run_local if rank == 0 else 0], dtype=torch.int32, device=device)
    if use_ddp and world > 1:
        dist.broadcast(go_t, src=0)
    if not bool(go_t.item()):
        return {"enabled": False, "reason": "low_remaining_budget"}

    prep_obj = [False, "uninitialized", [], [], [], {}]
    if rank == 0:
        try:
            cls6_list, cls10_list = _build_piece_class_partitions(ctok, stream)
            ok_sel, reason_sel, cal_payload, sel_stats = _select_unseen_repo_cal_docs(
                data_dir=data_dir,
                tmp_store_dir=tmp_store_dir,
                seed=seed,
                is_cpu_only=is_cpu_only,
            )
            prep_obj = [ok_sel, reason_sel, cal_payload, cls6_list, cls10_list, sel_stats]
        except Exception as exc:
            prep_obj = [False, f"prep_err:{type(exc).__name__}", [], [], [], {}]
    if use_ddp and world > 1:
        dist.broadcast_object_list(prep_obj, src=0)

    ok_sel, reason_sel, cal_payload, cls6_list, cls10_list, sel_stats = prep_obj
    if not ok_sel:
        return {"enabled": False, "reason": str(reason_sel)}

    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Synchronize exact exported DualSurface-folded FP32 weights onto all ranks for scorer-exact hidden states.
    for name, p in model.named_parameters():
        if rank == 0:
            assert folded_sd is not None
            buf = folded_sd[name].to(device=device, dtype=p.dtype).contiguous()
        else:
            buf = torch.empty_like(p, device=device)
        if use_ddp and world > 1:
            dist.broadcast(buf, src=0)
        p.data.copy_(buf)
    model.surface_rows = None
    model.head_surface_rows = None
    model.mark_weights_dirty()
    model.eval()
    W_head_fp32 = model.lm_head.weight.detach().float().clone()
    V, D = int(W_head_fp32.shape[0]), int(W_head_fp32.shape[1])
    act_dt = torch.bfloat16 if device.type == "cuda" else torch.float32

    g2_prev = getattr(M, "G2_EPILOGUE", False)
    M.G2_EPILOGUE = False
    saved_fns = (
        M._SLIDE_PRE,
        M._FULL_PRE,
        M._ATTN_POST,
        M._MLP_POST,
        M._MLP_POST_NORMED,
        M._MSG_GATE,
    )
    M._SLIDE_PRE = M._sliding_attn_pre
    M._FULL_PRE = M._full_attn_pre
    M._ATTN_POST = M._attn_out_and_sconv
    M._MLP_POST = M._mlp_and_sconv
    M._MLP_POST_NORMED = M._mlp_normed_and_sconv
    M._MSG_GATE = M._msg_gate_fn
    try:
        tagger = DP.ToolArgsTokenTagger(ctok)
        bos_id = int(ctok.bos_id)
        eos_id = int(ctok.eos_id)
        bos_t = torch.tensor([bos_id], dtype=torch.long, device=device)
        L_win = (min(max(32768, int(mcfg["seq_len"])), 32768) - 1) if device.type == "cuda" else (min(int(mcfg["seq_len"]), 1024) - 1)

        split_stats_loc = torch.zeros((6, 3), dtype=torch.float64, device=device)
        h_fit_chunks: list[torch.Tensor] = []
        y_fit_chunks: list[torch.Tensor] = []
        f_fit_chunks: list[torch.Tensor] = []
        c_fit_chunks: list[torch.Tensor] = []
        h_sel_chunks: list[torch.Tensor] = []
        y_sel_chunks: list[torch.Tensor] = []
        s_sel_chunks: list[torch.Tensor] = []
        c_sel_chunks: list[torch.Tensor] = []

        my_docs = cal_payload[rank::world]
        for txt, split_code in my_docs:
            ids = ctok.encode(txt)
            n_ids = len(ids)
            if n_ids < 2:
                continue
            offs = np.asarray(ctok.token_offsets(txt), dtype=np.int64).reshape(n_ids, 2)
            args_sp = _cal_tool_args_spans(txt)
            if not args_sp:
                continue
            mask_args = _cal_model_output_mask(offs, args_sp)
            if not mask_args.any():
                continue
            doc_bytes = float(sum(len(txt[a:b].encode("utf-8")) for a, b in args_sp))
            if doc_bytes <= 0.0:
                continue
            cats = tagger.tag_session_slice(np.asarray(ids, dtype=np.uint16), 0, n_ids)
            is_cpy = (cats == 7)

            scored_any = False
            syn_cnt_doc = 0
            cpy_cnt_doc = 0
            for lo, hi, s_prev, prepend in _cal_bpb_plan(n_ids, L_win, bos_id, int(ids[0])):
                off = 1 if prepend else 0
                s_eff = max(s_prev, lo + 1 - off)
                if s_eff >= hi or not mask_args[s_eff:hi].any():
                    continue
                seg = torch.as_tensor(ids[lo:hi], dtype=torch.long, device=device)
                x = torch.cat([bos_t, seg], dim=0) if prepend else seg
                cu, mx = M.doc_boundaries(x.unsqueeze(0), eos_id=eos_id)
                h = model.hidden(x, cu, mx)

                rel = np.flatnonzero(mask_args[s_eff:hi])
                tgt_idx = s_eff + rel
                pred_idx = tgt_idx - lo + off - 1
                p_t = torch.as_tensor(pred_idx, dtype=torch.long, device=device)
                h_sub = h.index_select(0, p_t).detach()
                y_sub = torch.as_tensor([ids[int(k)] for k in tgt_idx], dtype=torch.long, device=device)
                c_np = is_cpy[tgt_idx]
                c_sub = torch.as_tensor(c_np, dtype=torch.bool, device=device)
                k_sub = int(len(rel))
                cpy_k = int(c_np.sum())
                syn_cnt_doc += (k_sub - cpy_k)
                cpy_cnt_doc += cpy_k
                scored_any = True

                if split_code < 4:
                    h_fit_chunks.append(h_sub)
                    y_fit_chunks.append(y_sub)
                    f_fit_chunks.append(torch.full((k_sub,), int(split_code), dtype=torch.long, device=device))
                    c_fit_chunks.append(c_sub)
                else:
                    h_sel_chunks.append(h_sub)
                    y_sel_chunks.append(y_sub)
                    s_sel_chunks.append(torch.full((k_sub,), int(split_code - 4), dtype=torch.long, device=device))
                    c_sel_chunks.append(c_sub)

            if scored_any:
                split_stats_loc[split_code, 0] += doc_bytes
                split_stats_loc[split_code, 1] += float(syn_cnt_doc)
                split_stats_loc[split_code, 2] += float(cpy_cnt_doc)
    finally:
        M.G2_EPILOGUE = g2_prev
        (
            M._SLIDE_PRE,
            M._FULL_PRE,
            M._ATTN_POST,
            M._MLP_POST,
            M._MLP_POST_NORMED,
            M._MSG_GATE,
        ) = saved_fns

    if use_ddp and world > 1:
        dist.all_reduce(split_stats_loc, op=dist.ReduceOp.SUM)
    split_stats = split_stats_loc.cpu()
    if not bool((split_stats[0:4, 0] > 0.0).all().item() and (split_stats[4:6, 0] > 0.0).all().item()):
        return {"enabled": False, "reason": "empty_fold_or_select_split"}

    if h_fit_chunks:
        h_fit = torch.cat(h_fit_chunks, dim=0)
        y_fit = torch.cat(y_fit_chunks, dim=0)
        f_fit = torch.cat(f_fit_chunks, dim=0)
        c_fit = torch.cat(c_fit_chunks, dim=0)
    else:
        h_fit = torch.empty((0, D), dtype=act_dt, device=device)
        y_fit = torch.empty((0,), dtype=torch.long, device=device)
        f_fit = torch.empty((0,), dtype=torch.long, device=device)
        c_fit = torch.empty((0,), dtype=torch.bool, device=device)
    del h_fit_chunks, y_fit_chunks, f_fit_chunks, c_fit_chunks

    if h_sel_chunks:
        h_sel = torch.cat(h_sel_chunks, dim=0)
        y_sel = torch.cat(y_sel_chunks, dim=0)
        s_sel = torch.cat(s_sel_chunks, dim=0)
        c_sel = torch.cat(c_sel_chunks, dim=0)
    else:
        h_sel = torch.empty((0, D), dtype=act_dt, device=device)
        y_sel = torch.empty((0,), dtype=torch.long, device=device)
        s_sel = torch.empty((0,), dtype=torch.long, device=device)
        c_sel = torch.empty((0,), dtype=torch.bool, device=device)
    del h_sel_chunks, y_sel_chunks, s_sel_chunks, c_sel_chunks

    ln2 = math.log(2.0)
    W_base_cast = W_head_fp32.to(act_dt).contiguous()
    n_fit_loc = int(h_fit.shape[0])
    z_fit = torch.empty((n_fit_loc, V), dtype=torch.float32, device=device)
    for i0 in range(0, n_fit_loc, 4096):
        i1 = min(n_fit_loc, i0 + 4096)
        z_fit[i0:i1] = F.linear(h_fit[i0:i1], W_base_cast).float()
    del h_fit

    # 1. Global scalar 1/T_0 baseline on cal_fit
    t_grid = [0.92, 0.95, 0.97, 0.985, 1.0, 1.015, 1.03, 1.05, 1.08, 1.12]
    idx_one = t_grid.index(1.0)
    sc_nll_loc = torch.zeros(len(t_grid), dtype=torch.float64, device=device)
    if n_fit_loc > 0:
        for ti, t_val in enumerate(t_grid):
            inv_t = 1.0 / t_val
            for i0 in range(0, n_fit_loc, 4096):
                i1 = min(n_fit_loc, i0 + 4096)
                sc_nll_loc[ti] += F.cross_entropy(z_fit[i0:i1] * inv_t, y_fit[i0:i1], reduction="sum").double()
    if use_ddp and world > 1:
        dist.all_reduce(sc_nll_loc, op=dist.ReduceOp.SUM)
    fit_bytes_tot = float(split_stats[0:4, 0].sum().item())
    sc_bpbs = [float(sc_nll_loc[ti].item()) / (fit_bytes_tot * ln2) for ti in range(len(t_grid))]
    fit_bpb_raw = sc_bpbs[idx_one]
    best_ti = int(min(range(len(t_grid)), key=lambda k: sc_bpbs[k]))
    t0_best = float(t_grid[best_ti])
    inv_t0 = (1.0 / t0_best) if (fit_bpb_raw - sc_bpbs[best_ti] > 5e-5 and abs(t0_best - 1.0) > 1e-6) else 1.0

    cls6_gpu = torch.tensor(cls6_list, dtype=torch.long, device=device)
    cls10_gpu = torch.tensor(cls10_list, dtype=torch.long, device=device)

    def _eval_fit_folds(alpha_4k: torch.Tensor, cls_gpu: torch.Tensor) -> torch.Tensor:
        """Evaluates 4 OOF vectors alpha_4k [4, K] on their held-out folds f=0..3 -> [4, 3] (nll, syn_nll, cpy_nll)."""
        out_f = torch.zeros((4, 3), dtype=torch.float64, device=device)
        if n_fit_loc > 0:
            a_f32 = alpha_4k.to(device=device, dtype=torch.float32)
            for fi in range(4):
                m_va = (f_fit == fi)
                idx = torch.nonzero(m_va, as_tuple=False).squeeze(-1)
                if idx.numel() == 0:
                    continue
                scale_v = a_f32[fi][cls_gpu]
                for j0 in range(0, int(idx.numel()), 4096):
                    sl = idx[j0 : j0 + 4096]
                    lg = z_fit.index_select(0, sl) * scale_v.unsqueeze(0)
                    yy = y_fit.index_select(0, sl)
                    cc = c_fit.index_select(0, sl)
                    nll_v = F.cross_entropy(lg, yy, reduction="none").double()
                    out_f[fi, 0] += nll_v.sum()
                    m_syn = ~cc
                    if m_syn.any():
                        out_f[fi, 1] += nll_v[m_syn].sum()
                    if cc.any():
                        out_f[fi, 2] += nll_v[cc].sum()
        if use_ddp and world > 1:
            dist.all_reduce(out_f, op=dist.ReduceOp.SUM)
        return out_f.cpu()

    def _solve_oof_newton_4fold(lam: float, K_cur: int, cls_gpu: torch.Tensor, n_iter: int = 6) -> torch.Tensor:
        """Fits 4 repo-disjoint OOF vectors [4, K_cur] via exact second-order damped Newton-Raphson."""
        alphas = torch.full((4, K_cur), float(inv_t0), dtype=torch.float64)
        tgt_fold_loc = torch.zeros((4, K_cur), dtype=torch.float64, device=device)
        for fi in range(4):
            idx_f = torch.nonzero(f_fit == fi, as_tuple=False).squeeze(-1) if n_fit_loc > 0 else torch.empty((0,), dtype=torch.long, device=device)
            if idx_f.numel() > 0:
                zf = z_fit.index_select(0, idx_f)
                yf = y_fit.index_select(0, idx_f)
                zy = zf.gather(1, yf.unsqueeze(1)).squeeze(1).double()
                ycls = cls_gpu.index_select(0, yf)
                tgt_fold_loc[fi].scatter_add_(0, ycls, zy)
        if use_ddp and world > 1:
            dist.all_reduce(tgt_fold_loc, op=dist.ReduceOp.SUM)
        tgt_tot = tgt_fold_loc.sum(dim=0)
        tgt_tr = (tgt_tot.unsqueeze(0) - tgt_fold_loc).cpu()

        fit_b_f = split_stats[0:4, 0]
        fit_b_tr = float(fit_b_f.sum().item()) - fit_b_f
        eye_k = torch.eye(K_cur, dtype=torch.float64)

        for _ in range(n_iter):
            pack = torch.zeros((4, K_cur + K_cur * K_cur), dtype=torch.float64, device=device)
            if n_fit_loc > 0:
                a_dev = alphas.to(device=device, dtype=torch.float32)
                for fi in range(4):
                    idx_tr = torch.nonzero(f_fit != fi, as_tuple=False).squeeze(-1)
                    if idx_tr.numel() == 0:
                        continue
                    scale_v = a_dev[fi][cls_gpu]
                    g_sum = torch.zeros(K_cur, dtype=torch.float64, device=device)
                    H_sum = torch.zeros((K_cur, K_cur), dtype=torch.float64, device=device)
                    for j0 in range(0, int(idx_tr.numel()), 2048):
                        sl = idx_tr[j0 : j0 + 2048]
                        nb = int(sl.numel())
                        z_b = z_fit.index_select(0, sl)
                        probs = torch.softmax(z_b * scale_v.unsqueeze(0), dim=-1)
                        pz = probs * z_b
                        m_f = torch.zeros((nb, K_cur), dtype=torch.float32, device=device)
                        m_f.scatter_add_(1, cls_gpu.unsqueeze(0).expand(nb, -1), pz)
                        m_d = m_f.double()
                        pz2_v = (pz * z_b).sum(dim=0).double()
                        s_v = torch.zeros(K_cur, dtype=torch.float64, device=device)
                        s_v.scatter_add_(0, cls_gpu, pz2_v)
                        g_sum += m_d.sum(dim=0)
                        H_sum += torch.diag(s_v) - (m_d.t() @ m_d)
                    pack[fi, :K_cur] = g_sum
                    pack[fi, K_cur:] = H_sum.reshape(-1)
            if use_ddp and world > 1:
                dist.all_reduce(pack, op=dist.ReduceOp.SUM)
            pack_cpu = pack.cpu()
            for fi in range(4):
                inv_d = 1.0 / max(1e-9, float(fit_b_tr[fi].item()) * ln2)
                g_acc = pack_cpu[fi, :K_cur] - tgt_tr[fi]
                H_acc = pack_cpu[fi, K_cur:].reshape(K_cur, K_cur)
                g_J = inv_d * g_acc + lam * (alphas[fi] - float(inv_t0))
                H_J = inv_d * (0.5 * (H_acc + H_acc.t())) + (lam + 1e-6) * eye_k
                evals, evecs = torch.linalg.eigh(H_J)
                step_nr = evecs @ ((evecs.t() @ g_J) / evals.clamp_min(1e-6))
                max_st = float(step_nr.abs().max().item())
                if max_st > 0.20:
                    step_nr = step_nr * (0.20 / max_st)
                alphas[fi] = (alphas[fi] - step_nr).clamp(min=0.72 * float(inv_t0), max=1.38 * float(inv_t0))
        return alphas

    sc_oof_mat = _eval_fit_folds(torch.full((4, 6), float(inv_t0), dtype=torch.float64), cls6_gpu)
    fit_fold_bpb_sc = [float(sc_oof_mat[fi, 0].item()) / (float(split_stats[fi, 0].item()) * ln2) for fi in range(4)]
    oof_bpb_sc = float(sc_oof_mat[:, 0].sum().item()) / (fit_bytes_tot * ln2)
    oof_syn_sc = float(sc_oof_mat[:, 1].sum().item()) / max(1.0, float(split_stats[0:4, 1].sum().item()))
    oof_cpy_sc = float(sc_oof_mat[:, 2].sum().item()) / max(1.0, float(split_stats[0:4, 2].sum().item()))

    candidates: list[tuple[str, float, torch.Tensor, float]] = []
    if abs(inv_t0 - 1.0) > 1e-6:
        candidates.append(("scalar", 0.0, torch.full((V,), float(inv_t0), dtype=torch.float32, device=device), fit_bpb_raw - oof_bpb_sc))

    nr_iters = 2 if is_cpu_only else 6
    lam_grid = (0.02, 0.30) if is_cpu_only else (0.005, 0.02, 0.08, 0.30, 1.00)
    for K_cur, cls_gpu, min_oof_imp in ((6, cls6_gpu, 5e-5), (10, cls10_gpu, 1e-4)):
        for lam in lam_grid:
            alphas_4k = _solve_oof_newton_4fold(lam, K_cur, cls_gpu, n_iter=nr_iters)
            cand_mat = _eval_fit_folds(alphas_4k, cls_gpu)
            cand_bpb = float(cand_mat[:, 0].sum().item()) / (fit_bytes_tot * ln2)
            cand_syn = float(cand_mat[:, 1].sum().item()) / max(1.0, float(split_stats[0:4, 1].sum().item()))
            cand_cpy = float(cand_mat[:, 2].sum().item()) / max(1.0, float(split_stats[0:4, 2].sum().item()))
            fold_wins = sum(
                1
                for fi in range(4)
                if (float(cand_mat[fi, 0].item()) / (float(split_stats[fi, 0].item()) * ln2)) < fit_fold_bpb_sc[fi]
            )
            if (
                cand_bpb < oof_bpb_sc - min_oof_imp
                and fold_wins >= 3
                and cand_syn <= oof_syn_sc + 1e-3
                and cand_cpy <= oof_cpy_sc + 1e-3
            ):
                alpha_bag = alphas_4k.mean(dim=0).to(device=device, dtype=torch.float32)
                candidates.append((f"piece{K_cur}", float(lam), alpha_bag[cls_gpu], oof_bpb_sc - cand_bpb))

    del z_fit

    # 2. Exact post-BF16-cast split-half verification on untouched cal_select repos
    n_sel_loc = int(h_sel.shape[0])

    def _eval_select_bf16(scale_v_gpu: torch.Tensor | None) -> tuple[float, float, float, float, float]:
        W_eval = W_base_cast if scale_v_gpu is None else (W_head_fp32 * scale_v_gpu.unsqueeze(1)).to(act_dt).contiguous()
        acc = torch.zeros(4, dtype=torch.float64, device=device)
        if n_sel_loc > 0:
            for j0 in range(0, n_sel_loc, 4096):
                j1 = min(n_sel_loc, j0 + 4096)
                lg = F.linear(h_sel[j0:j1], W_eval).float()
                yy = y_sel[j0:j1]
                ss = s_sel[j0:j1]
                cc = c_sel[j0:j1]
                nll_v = F.cross_entropy(lg, yy, reduction="none").double()
                m_ev = (ss == 0)
                if m_ev.any():
                    acc[0] += nll_v[m_ev].sum()
                m_od = (ss == 1)
                if m_od.any():
                    acc[1] += nll_v[m_od].sum()
                m_sy = ~cc
                if m_sy.any():
                    acc[2] += nll_v[m_sy].sum()
                if cc.any():
                    acc[3] += nll_v[cc].sum()
        if use_ddp and world > 1:
            dist.all_reduce(acc, op=dist.ReduceOp.SUM)
        a_cpu = acc.cpu()
        b_ev = float(split_stats[4, 0].item())
        b_od = float(split_stats[5, 0].item())
        b_all = b_ev + b_od
        syn_toks = max(1.0, float((split_stats[4, 1] + split_stats[5, 1]).item()))
        cpy_toks = max(1.0, float((split_stats[4, 2] + split_stats[5, 2]).item()))
        return (
            float((a_cpu[0] + a_cpu[1]).item()) / (b_all * ln2),
            float(a_cpu[0].item()) / (b_ev * ln2),
            float(a_cpu[1].item()) / (b_od * ln2),
            float(a_cpu[2].item()) / syn_toks,
            float(a_cpu[3].item()) / cpy_toks,
        )

    sel_raw_all, sel_raw_ev, sel_raw_od, sel_raw_syn, sel_raw_cpy = _eval_select_bf16(None)
    min_sel_gain = 1e-5 if is_cpu_only else 1.5e-4
    best_sel_bpb = sel_raw_all
    best_cand = None

    for c_name, c_lam, c_scale_v, c_oof_gain in candidates:
        c_all, c_ev, c_od, c_syn, c_cpy = _eval_select_bf16(c_scale_v)
        if (
            c_all < best_sel_bpb
            and (sel_raw_all - c_all) >= min_sel_gain
            and c_ev < sel_raw_ev
            and c_od < sel_raw_od
            and c_syn <= sel_raw_syn + 1e-3
            and c_cpy <= sel_raw_cpy + 1e-3
        ):
            best_sel_bpb = c_all
            best_cand = (c_name, c_lam, c_scale_v.detach().cpu(), c_oof_gain, c_ev, c_od)

    del h_sel, y_sel, s_sel, c_sel, W_head_fp32, W_base_cast
    if device.type == "cuda":
        torch.cuda.empty_cache()

    win_obj = [False, "none", 0.0, 0.0, sel_raw_all, sel_raw_all, None]
    if rank == 0 and best_cand is not None:
        c_name, c_lam, scale_cpu, c_oof_gain, _, _ = best_cand
        win_obj = [True, c_name, c_lam, c_oof_gain, sel_raw_all, best_sel_bpb, scale_cpu]
    if use_ddp and world > 1:
        dist.broadcast_object_list(win_obj, src=0)

    folded, mode_win, lam_win, oof_gain_win, raw_bpb_out, cal_bpb_out, scale_cpu_win = win_obj
    if rank == 0 and folded and folded_sd is not None and scale_cpu_win is not None:
        folded_sd["lm_head.weight"].mul_(scale_cpu_win.to(dtype=folded_sd["lm_head.weight"].dtype).unsqueeze(1))

    cal_s = round(time.perf_counter() - t_cal0, 3)
    info = {
        "enabled": bool(folded),
        "mode": str(mode_win),
        "lam": round(float(lam_win), 4),
        "T0_fit": round(float(t0_best), 4),
        "oof_gain_bpb": round(float(oof_gain_win), 6),
        "select_raw_bpb": round(float(raw_bpb_out), 6),
        "select_cal_bpb": round(float(cal_bpb_out), 6),
        "select_gain_bpb": round(float(raw_bpb_out - cal_bpb_out), 6),
        "candidates_passed_oof": len(candidates),
        "cal_seconds": cal_s,
        **sel_stats,
    }
    if rank == 0:
        print("PIECE_TAU_CAL", json.dumps(info), flush=True)
    return info


