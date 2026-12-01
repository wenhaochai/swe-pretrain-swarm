"""Multi-Stage Out-of-Fold Ensemble Calibration (`calibrate_ens.py`) for `sr-22/exp03`:
  - Stage 1 (In-Fold): Distributed DDP training of `DualSessionPointer5V` (`d_in = sum(D_k)`) on
    diverse in-fold `<tool_call>` windows using stacked static member hidden states.
  - LPT Window Caching: Longest-Processing-Time (`LPT`) window-sharded (`g_idx % world == rank`)
    evaluation over `144` repo-disjoint unseen sessions (`96` OOF Wolpert + `48` Holdout) so no
    rank can stall before an NCCL collective (`KNOWN_FAILURES.draft.md` #2).
  - Stage 2a (OOF Per-Member `fast_ttt`): Selects per-member `fast_dyn_logits` config (`static`,
    `3ts_512_conj`, `3ts_256_conj`, `mlp_2ts_512_conj`, `mlp_2ts_256_conj`, `2ts_512_cons`) with
    doc-level win-fraction gating on the `96` unseen-repo OOF sessions.
  - Stage 2b (OOF Ensemble `(T_k, w_k)`): Optimizes temperature + probability-simplex weights
    `logsumexp_k(log_softmax(L_k / T_k) + log(w_k))` on OOF `tool_args` NLL.
  - Stage 2c (Wolpert OOS Pointer Fine-Tuning & Holdout Gate): Freezes `key, valkey, query, ctrl_in`
    and fine-tunes `ctrl_out` + `mix` (`20,010` params) on post-TTT, post-ensemble OOF log-probs,
    then monotonically gates `no_pointer` vs `Stage-1` vs `Stage-2` on the `48` Holdout sessions.
  - Stage 3 (`RenderCopyV2` Holdout Split Fit & Gate + End-to-End Multi-Doc Causality Check).
"""
import copy
import math
import time
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed as dist

from nanotb.score import (
    assistant_spans,
    model_output_mask,
    span_bytes,
    tool_args_spans,
    tool_call_spans,
)

import fast_ttt as FTTT
import model as M
import pointer_v2 as PV2
import rendercopy as RC


def get_dyn_candidates(smoke_mode: bool = False) -> List[dict]:
    cands = [
        {"name": "static", "enabled": False},
        {
            "name": "2ts_512_mid",
            "enabled": True,
            "chunk": 512,
            "eta_ultra": 0.0,
            "dec_ultra": 0.35,
            "eta_fast": 0.42,
            "dec_fast": 0.14,
            "eta_slow": 0.16,
            "dec_slow": 0.014,
            "eta_mlp": 0.0,
            "gamma_conj": 0.0,
            "r0_pow": 1.0,
            "max_rel_tan": 0.30,
            "step_clip_rel": 0.35,
        },
        {
            "name": "2ts_256_mid",
            "enabled": True,
            "chunk": 256,
            "eta_ultra": 0.0,
            "dec_ultra": 0.35,
            "eta_fast": 0.38,
            "dec_fast": 0.14,
            "eta_slow": 0.14,
            "dec_slow": 0.014,
            "eta_mlp": 0.0,
            "gamma_conj": 0.0,
            "r0_pow": 1.0,
            "max_rel_tan": 0.30,
            "step_clip_rel": 0.35,
        },
        {
            "name": "3ts_512_bal",
            "enabled": True,
            "chunk": 512,
            "eta_ultra": 0.28,
            "dec_ultra": 0.42,
            "eta_fast": 0.40,
            "dec_fast": 0.15,
            "eta_slow": 0.16,
            "dec_slow": 0.014,
            "eta_mlp": 0.0,
            "gamma_conj": 0.0,
            "r0_pow": 1.0,
            "max_rel_tan": 0.30,
            "step_clip_rel": 0.35,
        },
        {
            "name": "3ts_512_bal_conj",
            "enabled": True,
            "chunk": 512,
            "eta_ultra": 0.28,
            "dec_ultra": 0.42,
            "eta_fast": 0.40,
            "dec_fast": 0.15,
            "eta_slow": 0.16,
            "dec_slow": 0.014,
            "eta_mlp": 0.0,
            "gamma_conj": 0.10,
            "r0_pow": 1.0,
            "max_rel_tan": 0.30,
            "step_clip_rel": 0.35,
        },
        {
            "name": "3ts_256_bal",
            "enabled": True,
            "chunk": 256,
            "eta_ultra": 0.26,
            "dec_ultra": 0.42,
            "eta_fast": 0.36,
            "dec_fast": 0.15,
            "eta_slow": 0.14,
            "dec_slow": 0.014,
            "eta_mlp": 0.0,
            "gamma_conj": 0.0,
            "r0_pow": 1.0,
            "max_rel_tan": 0.30,
            "step_clip_rel": 0.35,
        },
        {
            "name": "3ts_512_mlp_bal",
            "enabled": True,
            "chunk": 64 if smoke_mode else 512,
            "eta_ultra": 0.26,
            "dec_ultra": 0.42,
            "eta_fast": 0.38,
            "dec_fast": 0.15,
            "eta_slow": 0.15,
            "dec_slow": 0.014,
            "eta_mlp": 0.18,
            "gamma_conj": 0.08,
            "r0_pow": 1.0,
            "max_rel_tan": 0.30,
            "step_clip_rel": 0.35,
        },
    ]
    if smoke_mode:
        return [cands[0], cands[1], cands[3], cands[6]]
    return cands


def _sync_remaining_seconds(deadline: Optional[float], device, use_ddp: bool, world: int, rank: int) -> float:
    rem = 1e9 if deadline is None else max(0.0, float(deadline - time.perf_counter()))
    t = torch.tensor([rem if rank == 0 else 0.0], dtype=torch.float64, device=device)
    if use_ddp and world > 1:
        dist.broadcast(t, src=0)
    return float(t.item())


@torch.no_grad()
def _member_window_hidden(
    m,
    rope_pair,
    ids_2d: torch.Tensor,
    eos_id: int,
    eot_id: int,
    return_last_pre_mlp: bool = False,
):
    T = ids_2d.shape[1]
    cu, _, pos_ids, doc_keep = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
    ids_flat = ids_2d.reshape(-1)
    log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
    sink_local = (~doc_keep) | (ids_flat == eot_id) if eot_id >= 0 else (~doc_keep)
    cos = rope_pair[0].index_select(0, pos_ids)
    sin = rope_pair[1].index_select(0, pos_ids)
    return m.hidden(
        ids_flat,
        cos,
        sin,
        doc_keep,
        cu,
        max(1, T),
        log_pos=log_pos,
        sink_local=sink_local,
        return_last_pre_mlp=return_last_pre_mlp,
    )


@torch.no_grad()
def _static_ens_logits_at_pos(
    models: list,
    Wh0s: list,
    h_members: list,
    pos: torch.Tensor,
    V: int,
    device,
) -> torch.Tensor:
    """Compute equal-weight static ensemble logits/log-probs ONLY at `pos` (`[Q, V]` FP32)."""
    Q = int(pos.numel())
    K = len(models)
    if Q == 0:
        return torch.empty((0, V), dtype=torch.float32, device=device)
    if K == 1:
        h0 = h_members[0].index_select(0, pos)
        return (h0 @ Wh0s[0].to(h0.dtype).t()).float()
    log_w = -math.log(float(K))
    acc = torch.empty((Q, V), dtype=torch.float32, device=device)
    for k_idx, hk in enumerate(h_members):
        hq = hk.index_select(0, pos)
        mk = (hq @ Wh0s[k_idx].to(hq.dtype).t()).float()
        M.fuse_member_logits_inplace(acc, mk, 1.0, log_w, first=(k_idx == 0))
    return acc


def fit_stage1_pointer(
    models: list,
    ropes: list,
    Wh0s: list,
    sids: dict,
    canon_t: torch.Tensor,
    emissions_t: torch.Tensor,
    train_docs_ids: list,
    seq_len: int,
    device,
    use_ddp: bool,
    world: int,
    rank: int,
    smoke_mode: bool = False,
    deadline: Optional[float] = None,
) -> Tuple[Optional[PV2.DualSessionPointer5V], dict]:
    """Stage 1: Distributed DDP training of `DualSessionPointer5V` on in-fold `<tool_call>` windows."""
    t0 = time.perf_counter()
    eos_id = int(sids["eos"])
    eot_id = int(sids["eot"])
    enter_id = int(sids["call_en"])
    leave_id = int(sids["call_ex"])
    if enter_id < 0 or len(train_docs_ids) == 0:
        return None, {"enabled": False, "reason": "no_call_token_or_docs"}

    d_in = sum(int(m.c["hidden"]) for m in models)
    V = int(models[0].c["vocab"])
    torch.manual_seed(20261201)
    ptr = PV2.DualSessionPointer5V(d_in, canon_t, emissions_t, head_dim=64).to(device=device, dtype=torch.float32)
    if use_ddp and world > 1:
        for p in ptr.parameters():
            dist.broadcast(p.data, src=0)

    # Collect valid in-fold windows containing `<tool_call>` positions
    rng = np.random.default_rng(7100 + rank * 131)
    max_win = min(int(seq_len), 512 if smoke_mode else int(seq_len))
    cand_windows = []
    doc_order = rng.permutation(len(train_docs_ids))
    max_collect = 12 if smoke_mode else 192
    for di in doc_order:
        arr = train_docs_ids[int(di)]
        n = len(arr)
        if n < 32:
            continue
        if n <= max_win:
            win = np.asarray(arr, dtype=np.int64)
        else:
            # Prefer tail/mid windows with rich history
            hi_start = n - max_win
            st = int(rng.integers(0, hi_start + 1))
            win = np.asarray(arr[st : st + max_win], dtype=np.int64)
        if enter_id in win[:-1]:
            cand_windows.append(win)
            if len(cand_windows) >= max_collect:
                break

    has_any = torch.tensor([1 if len(cand_windows) > 0 else 0], dtype=torch.long, device=device)
    if use_ddp and world > 1:
        dist.all_reduce(has_any, op=dist.ReduceOp.MIN)
    if int(has_any.item()) == 0:
        return None, {"enabled": False, "reason": "no_infold_call_windows"}

    rem_sec = _sync_remaining_seconds(deadline, device, use_ddp, world, rank)
    if smoke_mode:
        n_steps = 4
    else:
        # Budget at most ~35% of remaining calibration window for Stage 1
        n_steps = 192 if rem_sec >= 260.0 else (96 if rem_sec >= 150.0 else 32)
    step_t = torch.tensor([n_steps], dtype=torch.long, device=device)
    if use_ddp and world > 1:
        dist.broadcast(step_t, src=0)
    n_steps = int(step_t.item())

    opt = torch.optim.AdamW(ptr.parameters(), lr=3e-3, betas=(0.9, 0.95), weight_decay=0.01)
    max_q = 64 if smoke_mode else 320
    tot_gain_nats = 0.0
    tot_q = 0

    for step in range(n_steps):
        # Synchronized wall-clock guard every 16 steps so all ranks exit simultaneously
        if step > 0 and (step % 16 == 0) and deadline is not None:
            rem_now = _sync_remaining_seconds(deadline, device, use_ddp, world, rank)
            if rem_now < 120.0:
                break

        lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / max(1, n_steps)))
        for pg in opt.param_groups:
            pg["lr"] = 3e-3 * lr_mult

        win_np = cand_windows[step % len(cand_windows)]
        ids_1d = torch.from_numpy(win_np).to(device=device, dtype=torch.long)
        seq = ids_1d[:-1]
        tgt_all = ids_1d[1:]
        all_ix = PV2.call_positions(seq, enter_id, leave_id, eot_id, eos=eos_id)

        opt.zero_grad(set_to_none=True)
        if all_ix.numel() > 0:
            if all_ix.numel() > max_q:
                perm = torch.randperm(all_ix.numel(), generator=torch.Generator(device=device).manual_seed(9000 + step * 37 + rank))
                q_pos = all_ix.index_select(0, perm[:max_q]).sort().values
            else:
                q_pos = all_ix

            with torch.no_grad():
                ids_2d = seq.unsqueeze(0)
                h_members = [
                    _member_window_hidden(models[k], ropes[k], ids_2d, eos_id, eot_id, return_last_pre_mlp=False)
                    for k in range(len(models))
                ]
                h_cat = PV2.stack_member_hiddens(h_members)
                lm_q = _static_ens_logits_at_pos(models, Wh0s, h_members, q_pos, V, device)
                tgt_q = tgt_all.index_select(0, q_pos)

            state = ptr.prepare(seq, h_cat, sids)
            loss_vec, base_vec = ptr(seq, h_cat, q_pos, lm_q, state, target=tgt_q)
            loss = loss_vec.mean()
            loss.backward()
            tot_gain_nats += float((base_vec.detach() - loss_vec.detach()).sum().item())
            tot_q += int(q_pos.numel())
        else:
            # Zero-grad dummy touch so all parameters have `.grad` for collective all_reduce
            dummy = sum(p.sum() * 0.0 for p in ptr.parameters())
            dummy.backward()

        if use_ddp and world > 1:
            for p in ptr.parameters():
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                p.grad.div_(float(world))
        torch.nn.utils.clip_grad_norm_(ptr.parameters(), 1.0)
        opt.step()

    stats = torch.tensor([tot_gain_nats, float(tot_q)], dtype=torch.float64, device=device)
    if use_ddp and world > 1:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    ptr.eval()
    avg_gain = float(stats[0].item()) / max(1.0, float(stats[1].item()))
    return ptr, {
        "enabled": True,
        "steps": int(step + 1) if n_steps > 0 else 0,
        "train_queries": int(stats[1].item()),
        "infold_avg_gain_nats_per_tok": round(avg_gain, 5),
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def _extract_unseen_windows(unseen_texts: List[str], n_oof_docs: int, ctok, seq_len: int):
    """Build exact `nanotb.score` `tool_args` sliding windows (`stride = L // 2`) across `144` unseen sessions."""
    L = int(seq_len)
    stride = max(1, L // 2)
    n_docs = len(unseen_texts)
    doc_bytes = np.zeros(n_docs, dtype=np.float64)
    doc_splits = np.zeros(n_docs, dtype=np.int64)  # 0 = OOF (Wolpert), 1 = Holdout
    all_wins = []

    for d, text in enumerate(unseen_texts):
        split = 0 if d < n_oof_docs else 1
        doc_splits[d] = split
        asst = assistant_spans(text)
        tc = tool_call_spans(text, asst)
        arg_spans = tool_args_spans(text, tc)
        b_cnt = span_bytes(text, arg_spans)
        if b_cnt <= 0:
            continue
        ids = ctok.encode(text)
        if len(ids) < 2:
            continue
        offs = np.asarray(ctok.token_offsets(text), dtype=np.int64)
        mask = model_output_mask(text, offs, arg_spans)
        if not bool(np.any(mask[1:])):
            continue
        doc_bytes[d] = float(b_cnt)
        n = len(ids)
        prev_end = 1
        w_idx = 0
        for start in range(0, n, stride):
            end = min(n, start + L)
            if end - start < 2:
                break
            y = ids[start:end]
            # Target index `t_global = start + j + 1` is scored in this window iff `t_global >= prev_end`
            j_lo = max(0, prev_end - start - 1)
            eval_j = [j for j in range(j_lo, len(y) - 1) if mask[start + j + 1]]
            if eval_j:
                all_wins.append({
                    "doc_idx": d,
                    "split": split,
                    "win_idx": w_idx,
                    "y": y,
                    "eval_pos": np.asarray(eval_j, dtype=np.int64),
                })
            prev_end = end
            w_idx += 1
            if end == n:
                break

    # LPT sort: longest windows first so every rank receives nearly identical token & O(Q*T) work
    all_wins.sort(key=lambda w: (-len(w["y"]), w["doc_idx"], w["win_idx"]))
    return all_wins, doc_bytes, doc_splits


@torch.no_grad()
def _eval_pointer_on_cached_split(
    local_wins: list,
    target_split: int,
    ptr: Optional[PV2.DualSessionPointer5V],
    sids: dict,
    doc_bytes: np.ndarray,
    device,
    use_ddp: bool,
    world: int,
) -> np.ndarray:
    """Evaluate exact per-doc `tool_args` NLL (in nats) on `target_split` (`0 = OOF`, `1 = Holdout`)."""
    n_docs = len(doc_bytes)
    nll_t = torch.zeros(n_docs, dtype=torch.float64, device=device)
    for w in local_wins:
        if w["split"] != target_split:
            continue
        d = w["doc_idx"]
        ens_keep = w["ens_keep"].to(device=device, dtype=torch.float32)
        eval_in_keep = w["eval_in_keep"].to(device=device, dtype=torch.long)

        if ptr is not None and w["call_in_keep"].numel() > 0:
            seq = w["y_t"].to(device=device)
            h_cat = w["h_cat_cpu"].to(device=device, dtype=torch.float32)
            all_ix = w["all_ix_t"].to(device=device)
            call_in_keep = w["call_in_keep"].to(device=device, dtype=torch.long)
            work_keep = ens_keep.clone()
            state = ptr.prepare(seq, h_cat, sids)
            for s0 in range(0, int(all_ix.numel()), 256):
                sl = slice(s0, min(int(all_ix.numel()), s0 + 256))
                q_ix = all_ix[sl]
                k_ix = call_in_keep[sl]
                work_keep[k_ix] = ptr(seq, h_cat, q_ix, work_keep.index_select(0, k_ix), state)
            ev_rows = work_keep.index_select(0, eval_in_keep)
        else:
            ev_rows = ens_keep.index_select(0, eval_in_keep)

        ev_lp = F.log_softmax(ev_rows, dim=-1)
        tgt = w["eval_tgt_t"].to(device=device)
        nll = -ev_lp.gather(1, tgt[:, None]).squeeze(1).double().sum()
        nll_t[d] += nll

    if use_ddp and world > 1:
        dist.all_reduce(nll_t, op=dist.ReduceOp.SUM)
    return nll_t.cpu().numpy()


def _bpb_from_doc_nll(doc_nll: np.ndarray, doc_bytes: np.ndarray, doc_splits: np.ndarray, split: int) -> float:
    mask = (doc_splits == split) & (doc_bytes > 0)
    tot_b = float(doc_bytes[mask].sum())
    if tot_b <= 0.0:
        return 0.0
    return float(doc_nll[mask].sum()) / (tot_b * math.log(2.0))


def calibrate_ensemble_and_save(
    models: List[torch.nn.Module],
    head_fishers: List[Optional[torch.Tensor]],
    ctok,
    seq_len: int,
    train_ptr_docs_ids: list,
    unseen_texts: List[str],
    n_oof_docs: int,
    device,
    use_ddp: bool,
    world: int,
    rank: int,
    smoke_mode: bool = False,
    enable_rendercopy: bool = True,
    deadline: Optional[float] = None,
) -> Tuple[dict, Optional[PV2.DualSessionPointer5V], Optional[dict]]:
    """Run full 3-stage post-loop calibration and return `(calib_summary, winning_pointer, winning_bonus_sd)`."""
    t_start = time.perf_counter()
    K = len(models)
    assert K >= 1
    V = int(models[0].c["vocab"])
    eos_id = int(models[0].c.get("eos_id", M.EOS_ID))
    bos_id = int(models[0].c.get("bos_id", M.BOS_ID))
    role_tbl = M.build_vocab_role_tables(ctok, V, bos_id, eos_id)
    cfg_eot = int(models[0].c.get("eot_id", -1))
    eot_id = cfg_eot if cfg_eot >= 0 else int(role_tbl.get("eot_id", -1))
    sids = PV2.extract_special_ids(ctok, eos_id=eos_id, bos_id=bos_id, eot_id=eot_id)

    ropes = []
    Wh0s = []
    fishers_dev = []
    for k_idx, m in enumerate(models):
        m.eval()
        r_dim = int(m.c.get("rope_dim", m.c["head_dim"] // 2))
        ropes.append(M.rope_tables(int(seq_len), r_dim, float(m.c["rope_theta"]), device))
        Wh0s.append(m.lm_head.weight.detach().float().contiguous())
        f_k = head_fishers[k_idx]
        fishers_dev.append(f_k.to(device=device, dtype=torch.float32).contiguous() if f_k is not None else None)

    _, bij_np, canon_lut_np, _ = M.build_transducer_conjugate_tables(ctok, V)
    bij_lut = (
        torch.from_numpy(bij_np).to(device=device, dtype=torch.long)
        if bool((bij_np >= 0).any())
        else None
    )

    ptr_keys, ptr_emissions = PV2.build_tables(ctok, canon_lut_np)

    # =========================================================================
    # STAGE 1: In-Fold `DualSessionPointer5V` DDP Training (`1,024` windows)
    # =========================================================================
    ptr_stage1, stage1_info = fit_stage1_pointer(
        models=models,
        ropes=ropes,
        Wh0s=Wh0s,
        sids=sids,
        canon_t=ptr_keys,
        emissions_t=ptr_emissions,
        train_docs_ids=train_ptr_docs_ids,
        seq_len=seq_len,
        device=device,
        use_ddp=use_ddp,
        world=world,
        rank=rank,
        smoke_mode=smoke_mode,
        deadline=deadline,
    )

    # =========================================================================
    # LPT WINDOW EXTRACTION & STATIC TRUNK CACHING OVER UNSEEN SESSIONS
    # =========================================================================
    t_cache0 = time.perf_counter()
    if len(unseen_texts) >= 4:
        n_oof_eff = min(max(2, int(n_oof_docs)), len(unseen_texts) - 2)
    elif len(unseen_texts) >= 2:
        n_oof_eff = len(unseen_texts) // 2
    else:
        n_oof_eff = len(unseen_texts)

    all_wins, doc_bytes, doc_splits = _extract_unseen_windows(unseen_texts, n_oof_eff, ctok, seq_len)
    has_oof = bool(((doc_splits == 0) & (doc_bytes > 0)).any())
    has_hold = bool(((doc_splits == 1) & (doc_bytes > 0)).any())
    if not has_oof:
        return (
            {
                "status": "fallback_no_oof_windows",
                "member_dyn_cfgs": [{"enabled": False} for _ in range(K)],
                "ens_temps": [1.0] * K,
                "ens_weights": [1.0 / float(K)] * K,
                "holdout_noptr_bpb": 0.0,
                "winning_holdout_ptr_bpb": 0.0,
                "winning_pointer": "stage1_fallback" if ptr_stage1 is not None else "none",
                "pointer": stage1_info,
                "rendercopy": {"enabled": False},
                "causal_max_diff": 0.0,
            },
            ptr_stage1,
            None,
        )
    # If tiny smoke corpus had no separate holdout window, mirror OOF as holdout safely
    if not has_hold:
        doc_splits[:] = 0
        mirror_hold_from_oof = True
    else:
        mirror_hold_from_oof = False

    my_raw_wins = [all_wins[g_i] for g_i in range(rank, len(all_wins), world)]
    enter_id = int(sids["call_en"])
    leave_id = int(sids["call_ex"])

    local_wins = []
    with torch.no_grad():
        for w in my_raw_wins:
            y = w["y"]
            y_np = np.asarray(y, dtype=np.int64)
            y_t = torch.from_numpy(y_np).to(device=device, dtype=torch.long)
            ids_2d = y_t.unsqueeze(0)
            w_np, reset_np = M.compute_causal_role_and_reset(y, role_tbl, w_think_ident=0.12)

            all_ix_t = PV2.call_positions(y_t, enter_id, leave_id, eot_id, eos=eos_id)
            all_ix_np = all_ix_t.cpu().numpy()
            eval_pos_np = w["eval_pos"]

            if enable_rendercopy and (not smoke_mode) and (w["split"] == 1 or mirror_hold_from_oof):
                rc_p, rc_c, rc_f = RC.candidates(y, ctok, eos_id=eos_id)
                sel_rc = np.isin(rc_p, eval_pos_np)
                rc_p, rc_c, rc_f = rc_p[sel_rc], rc_c[sel_rc], rc_f[sel_rc]
            else:
                rc_p = np.empty(0, dtype=np.int64)
                rc_c = np.empty((0, RC.K), dtype=np.int64)
                rc_f = np.empty((0, RC.K, RC.NF), dtype=np.float32)

            keep_np = np.unique(np.concatenate([eval_pos_np, all_ix_np, rc_p]))
            eval_in_keep = np.searchsorted(keep_np, eval_pos_np)
            call_in_keep = np.searchsorted(keep_np, all_ix_np)
            rc_in_keep = np.searchsorted(keep_np, rc_p)

            mem_states = []
            h_list_gpu = []
            for k_idx, m in enumerate(models):
                h_k, x_mid_k, h_mlp_k, _ = _member_window_hidden(
                    m, ropes[k_idx], ids_2d, eos_id, eot_id, return_last_pre_mlp=True
                )
                h_list_gpu.append(h_k)
                mem_states.append((
                    h_k.detach().cpu(),
                    x_mid_k.detach().cpu() if x_mid_k is not None else None,
                    h_mlp_k.detach().cpu() if h_mlp_k is not None else None,
                    None,
                ))
            h_cat_cpu = PV2.stack_member_hiddens(h_list_gpu).detach().cpu()
            del h_list_gpu

            local_wins.append({
                "doc_idx": int(w["doc_idx"]),
                "split": int(w["split"]),
                "y": y,
                "y_t": y_t.cpu(),
                "w_np": w_np,
                "reset_np": reset_np,
                "eval_pos_np": eval_pos_np,
                "eval_tgt_t": torch.from_numpy(y_np[eval_pos_np + 1]).to(dtype=torch.long),
                "all_ix_t": all_ix_t.cpu(),
                "keep_t": torch.from_numpy(keep_np).to(dtype=torch.long),
                "eval_in_keep": torch.from_numpy(eval_in_keep).to(dtype=torch.long),
                "call_in_keep": torch.from_numpy(call_in_keep).to(dtype=torch.long),
                "rc_p": rc_p,
                "rc_c": rc_c,
                "rc_f": rc_f,
                "rc_in_keep": torch.from_numpy(rc_in_keep).to(dtype=torch.long),
                "mem_states": mem_states,
                "h_cat_cpu": h_cat_cpu,
                "mem_keep_logits": [None] * K,
            })

    cache_wall = time.perf_counter() - t_cache0

    # =========================================================================
    # STAGE 2a: Per-Member `fast_ttt` Candidate Selection on OOF (`96` docs)
    # =========================================================================
    t_ttt0 = time.perf_counter()
    cands = get_dyn_candidates(smoke_mode=smoke_mode)
    n_cands = len(cands)
    n_docs = len(doc_bytes)
    oof_doc_mask = (doc_splits == 0) & (doc_bytes > 0)
    n_oof_valid = int(oof_doc_mask.sum())

    chosen_dyn_cfgs = []
    member_ttt_reports = []

    with torch.no_grad():
        for k_idx, m in enumerate(models):
            doc_nll = torch.zeros((n_cands, n_docs), dtype=torch.float64, device=device)
            Wh0_k = Wh0s[k_idx]
            fsh_k = fishers_dev[k_idx]

            for w in local_wins:
                if w["split"] != 0:
                    continue
                d = w["doc_idx"]
                h_cpu, xm_cpu, hm_cpu, es_cpu = w["mem_states"][k_idx]
                h_st = h_cpu.to(device=device, non_blocking=True)
                xm = xm_cpu.to(device=device, non_blocking=True) if xm_cpu is not None else None
                hm = hm_cpu.to(device=device, non_blocking=True) if hm_cpu is not None else None
                es = es_cpu.to(device=device, non_blocking=True) if es_cpu is not None else None
                y_t = w["y_t"].to(device=device, non_blocking=True)
                w_tgt = torch.from_numpy(w["w_np"]).to(device=device, dtype=torch.float32)
                ev_pos = torch.from_numpy(w["eval_pos_np"]).to(device=device, dtype=torch.long)
                ev_tgt = w["eval_tgt_t"].to(device=device, non_blocking=True)

                for ci, dc in enumerate(cands):
                    lg = FTTT.fast_dyn_logits(
                        m, Wh0_k, h_st, xm, hm, es,
                        y_t, w_tgt, w["w_np"], w["reset_np"], fsh_k, dc, bij_lut=bij_lut,
                    )
                    ev_lp = F.log_softmax(lg.index_select(0, ev_pos), dim=-1)
                    nll = -ev_lp.gather(1, ev_tgt[:, None]).squeeze(1).double().sum()
                    doc_nll[ci, d] += nll

            if use_ddp and world > 1:
                dist.all_reduce(doc_nll, op=dist.ReduceOp.SUM)
            dn_np = doc_nll.cpu().numpy()
            static_bpb = _bpb_from_doc_nll(dn_np[0], doc_bytes, doc_splits, 0)

            best_ci = 0
            best_obj = static_bpb
            cand_summary = []
            min_gain = -0.0002 if n_oof_valid >= 16 else 0.0
            min_win = 0.55 if n_oof_valid >= 16 else 0.50

            for ci, dc in enumerate(cands):
                bpb_i = _bpb_from_doc_nll(dn_np[ci], doc_bytes, doc_splits, 0)
                if ci == 0:
                    win_frac = 0.0
                else:
                    wins = int((dn_np[ci, oof_doc_mask] < dn_np[0, oof_doc_mask] - 1e-6).sum())
                    win_frac = wins / float(max(1, n_oof_valid))
                cand_summary.append({
                    "name": dc["name"],
                    "oof_bpb": round(bpb_i, 6),
                    "delta_bpb": round(bpb_i - static_bpb, 6),
                    "doc_win_frac": round(win_frac, 4),
                })
                if ci > 0 and (bpb_i - static_bpb) <= min_gain and win_frac >= min_win and bpb_i < best_obj:
                    best_ci = ci
                    best_obj = bpb_i

            chosen_cfg = dict(cands[best_ci])
            chosen_name = chosen_cfg.pop("name", "static")
            chosen_dyn_cfgs.append(chosen_cfg)
            member_ttt_reports.append({
                "member_idx": k_idx,
                "chosen_name": chosen_name,
                "static_oof_bpb": round(static_bpb, 6),
                "chosen_oof_bpb": round(best_obj, 6),
                "candidates": cand_summary,
            })

            # Materialize `mem_keep_logits[k_idx]` on ALL local windows (OOF + Holdout) for the winning `chosen_cfg`
            # and immediately free `(xm_cpu, hm_cpu, es_cpu)` to reclaim host memory!
            for w in local_wins:
                h_cpu, xm_cpu, hm_cpu, es_cpu = w["mem_states"][k_idx]
                h_st = h_cpu.to(device=device, non_blocking=True)
                xm = xm_cpu.to(device=device, non_blocking=True) if xm_cpu is not None else None
                hm = hm_cpu.to(device=device, non_blocking=True) if hm_cpu is not None else None
                es = es_cpu.to(device=device, non_blocking=True) if es_cpu is not None else None
                y_t = w["y_t"].to(device=device, non_blocking=True)
                w_tgt = torch.from_numpy(w["w_np"]).to(device=device, dtype=torch.float32)
                keep_dev = w["keep_t"].to(device=device, non_blocking=True)

                lg_full = FTTT.fast_dyn_logits(
                    m, Wh0_k, h_st, xm, hm, es,
                    y_t, w_tgt, w["w_np"], w["reset_np"], fsh_k, chosen_cfg, bij_lut=bij_lut,
                )
                w["mem_keep_logits"][k_idx] = lg_full.index_select(0, keep_dev).detach().cpu()
                w["mem_states"][k_idx] = None

    ttt_wall = time.perf_counter() - t_ttt0

    # =========================================================================
    # STAGE 2b: Ensemble `(T_k, w_k)` Calibration on OOF `tool_args` NLL
    # =========================================================================
    t_ens0 = time.perf_counter()
    ens_temps = [1.0] * K
    ens_weights = [1.0 / float(K)] * K
    oof_tot_bytes = float(doc_bytes[oof_doc_mask].sum())

    # Gather per-member OOF `eval_pos` logits for exact temperature + simplex weight search
    temp_grid = [0.90, 0.94, 0.97, 1.00, 1.03, 1.06] if not smoke_mode else [0.96, 1.00, 1.04]
    with torch.no_grad():
        for k_idx in range(K):
            t_nll = torch.zeros(len(temp_grid), dtype=torch.float64, device=device)
            for w in local_wins:
                if w["split"] != 0:
                    continue
                ev_k = w["mem_keep_logits"][k_idx].index_select(0, w["eval_in_keep"]).to(device=device)
                tgt = w["eval_tgt_t"].to(device=device)
                for ti, temp in enumerate(temp_grid):
                    lp = F.log_softmax(ev_k * (1.0 / temp), dim=-1)
                    t_nll[ti] += -lp.gather(1, tgt[:, None]).squeeze(1).double().sum()
            if use_ddp and world > 1:
                dist.all_reduce(t_nll, op=dist.ReduceOp.SUM)
            best_ti = int(torch.argmin(t_nll).item())
            # Require measurable gain over T=1.0 to deviate from unit temperature
            idx_one = temp_grid.index(1.00)
            if float(t_nll[best_ti].item()) < float(t_nll[idx_one].item()) - 1e-4 * oof_tot_bytes:
                ens_temps[k_idx] = float(temp_grid[best_ti])

        if K == 2:
            w0_grid = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70] if not smoke_mode else [0.40, 0.50, 0.60]
            # Compare `(T_0=1, T_1=1, w=0.5)` baseline vs `(ens_temps, w0)` grid
            cand_pairs = [(1.0, 1.0, 0.50)] + [(ens_temps[0], ens_temps[1], w0) for w0 in w0_grid]
            p_nll = torch.zeros(len(cand_pairs), dtype=torch.float64, device=device)
            for w in local_wins:
                if w["split"] != 0:
                    continue
                ev0 = w["mem_keep_logits"][0].index_select(0, w["eval_in_keep"]).to(device=device)
                ev1 = w["mem_keep_logits"][1].index_select(0, w["eval_in_keep"]).to(device=device)
                tgt = w["eval_tgt_t"].to(device=device)
                for pi, (t0_v, t1_v, w0_v) in enumerate(cand_pairs):
                    lp0 = F.log_softmax(ev0 * (1.0 / t0_v), dim=-1) + math.log(w0_v)
                    lp1 = F.log_softmax(ev1 * (1.0 / t1_v), dim=-1) + math.log(1.0 - w0_v)
                    lp_mix = torch.logaddexp(lp0, lp1)
                    p_nll[pi] += -lp_mix.gather(1, tgt[:, None]).squeeze(1).double().sum()
            if use_ddp and world > 1:
                dist.all_reduce(p_nll, op=dist.ReduceOp.SUM)
            best_pi = int(torch.argmin(p_nll).item())
            accepted_pi = (
                best_pi
                if (best_pi > 0 and float(p_nll[best_pi].item()) < float(p_nll[0].item()) - 1e-4 * oof_tot_bytes)
                else 0
            )
            t0_b, t1_b, w0_b = cand_pairs[accepted_pi]
            ens_temps = [float(t0_b), float(t1_b)]
            ens_weights = [float(w0_b), float(1.0 - w0_b)]
            oof_ens_noptr_bpb = float(p_nll[accepted_pi].item()) / (
                max(1.0, oof_tot_bytes) * math.log(2.0)
            )
        else:
            oof_ens_noptr_bpb = member_ttt_reports[0]["chosen_oof_bpb"]

        # Fuse `mem_keep_logits` across members into `w["ens_keep"]` matching `EnsembleRunner.logits` bit-for-bit,
        # and free `mem_keep_logits` immediately!
        single_unscaled = (K == 1) and (abs(ens_temps[0] - 1.0) < 1e-6)
        log_ws = [math.log(w_v) for w_v in ens_weights]
        for w in local_wins:
            if single_unscaled:
                w["ens_keep"] = w["mem_keep_logits"][0]
            else:
                n_k = int(w["keep_t"].numel())
                acc_gpu = torch.empty((n_k, V), dtype=torch.float32, device=device)
                for k_idx in range(K):
                    mk_gpu = w["mem_keep_logits"][k_idx].to(device=device, non_blocking=True)
                    M.fuse_member_logits_inplace(
                        acc_gpu, mk_gpu, ens_temps[k_idx], log_ws[k_idx], first=(k_idx == 0)
                    )
                w["ens_keep"] = acc_gpu.detach().cpu()
            w["mem_keep_logits"] = None
            w["mem_states"] = None

    ens_wall = time.perf_counter() - t_ens0

    # =========================================================================
    # STAGE 2c: Wolpert Out-of-Fold Fine-Tuning of `DualSessionPointer5V` (`mix` + `ctrl_out`)
    #           & Strict Monotonic Holdout Gating (`48` Disjoint Sessions)
    # =========================================================================
    t_wol0 = time.perf_counter()
    eval_split = 0 if mirror_hold_from_oof else 1

    nll_noptr = _eval_pointer_on_cached_split(
        local_wins, eval_split, None, sids, doc_bytes, device, use_ddp, world
    )
    hold_noptr_bpb = _bpb_from_doc_nll(nll_noptr, doc_bytes, doc_splits, eval_split)

    winning_ptr = None
    winning_ptr_name = "none"
    winning_hold_bpb = hold_noptr_bpb
    hold_stage1_bpb = None
    hold_stage2_bpb = None

    if ptr_stage1 is not None:
        nll_s1 = _eval_pointer_on_cached_split(
            local_wins, eval_split, ptr_stage1, sids, doc_bytes, device, use_ddp, world
        )
        hold_stage1_bpb = _bpb_from_doc_nll(nll_s1, doc_bytes, doc_splits, eval_split)
        if hold_stage1_bpb < winning_hold_bpb - (0.0 if smoke_mode else 1e-4):
            winning_ptr = ptr_stage1
            winning_ptr_name = "stage1_infold"
            winning_hold_bpb = hold_stage1_bpb

        # Fine-tune `ctrl_out` + `mix` on OOF windows (`split == 0`) with L2 anchor toward Stage 1
        oof_call_wins = [w for w in local_wins if w["split"] == 0 and w["all_ix_t"].numel() > 0]
        has_oof_calls = torch.tensor([1 if len(oof_call_wins) > 0 else 0], dtype=torch.long, device=device)
        if use_ddp and world > 1:
            dist.all_reduce(has_oof_calls, op=dist.ReduceOp.MIN)

        rem_wol = _sync_remaining_seconds(deadline, device, use_ddp, world, rank)
        if int(has_oof_calls.item()) > 0 and rem_wol >= (5.0 if smoke_mode else 45.0):
            ptr_stage2 = copy.deepcopy(ptr_stage1).to(device=device, dtype=torch.float32)
            ptr_stage2.train()
            for name, p in ptr_stage2.named_parameters():
                p.requires_grad_(name.startswith("ctrl_out.") or name.startswith("mix."))

            trainable_params = [p for p in ptr_stage2.parameters() if p.requires_grad]
            anchor_weights = [p.detach().clone() for p in trainable_params]
            opt_w = torch.optim.AdamW(trainable_params, lr=1.5e-3, betas=(0.9, 0.95), weight_decay=0.0)
            n_wol_steps = 3 if smoke_mode else 64
            max_q_wol = 64 if smoke_mode else 320

            # Precompute detached Stage-1 `prepare()` state? No, `prepare()` is O(T) (`< 0.4 ms` on H100), recomputing under no_grad uses 0 extra RAM!
            for ws_step in range(n_wol_steps):
                lr_m = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * ws_step / max(1, n_wol_steps)))
                for pg in opt_w.param_groups:
                    pg["lr"] = 1.5e-3 * lr_m

                w = oof_call_wins[ws_step % len(oof_call_wins)]
                seq = w["y_t"].to(device=device)
                h_cat = w["h_cat_cpu"].to(device=device, dtype=torch.float32)
                all_ix = w["all_ix_t"].to(device=device)
                call_in_keep = w["call_in_keep"].to(device=device)
                ens_keep = w["ens_keep"].to(device=device, dtype=torch.float32)

                # Guard out last position if `all_ix` ever reaches `len(seq) - 1` (`target = seq[pos + 1]`)
                valid_q = all_ix < (seq.numel() - 1)
                all_ix = all_ix[valid_q]
                call_in_keep = call_in_keep[valid_q]

                opt_w.zero_grad(set_to_none=True)
                if all_ix.numel() > 0:
                    if all_ix.numel() > max_q_wol:
                        perm = torch.randperm(
                            all_ix.numel(),
                            generator=torch.Generator(device=device).manual_seed(31000 + ws_step * 41 + rank),
                        )
                        sel = perm[:max_q_wol].sort().values
                        q_pos = all_ix.index_select(0, sel)
                        k_pos = call_in_keep.index_select(0, sel)
                    else:
                        q_pos = all_ix
                        k_pos = call_in_keep

                    with torch.no_grad():
                        state = ptr_stage2.prepare(seq, h_cat, sids)
                        lm_q = ens_keep.index_select(0, k_pos)
                        tgt_q = seq.index_select(0, q_pos + 1)

                    loss_vec, _ = ptr_stage2(seq, h_cat, q_pos, lm_q, state, target=tgt_q)
                    reg = sum((p - p0).square().sum() for p, p0 in zip(trainable_params, anchor_weights))
                    loss_w = loss_vec.mean() + 1e-2 * reg
                    loss_w.backward()
                else:
                    dummy = sum(p.sum() * 0.0 for p in trainable_params)
                    dummy.backward()

                if use_ddp and world > 1:
                    for p in trainable_params:
                        if p.grad is None:
                            p.grad = torch.zeros_like(p)
                        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                        p.grad.div_(float(world))
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                opt_w.step()

            ptr_stage2.eval()
            for p in ptr_stage2.parameters():
                p.requires_grad_(True)

            nll_s2 = _eval_pointer_on_cached_split(
                local_wins, eval_split, ptr_stage2, sids, doc_bytes, device, use_ddp, world
            )
            hold_stage2_bpb = _bpb_from_doc_nll(nll_s2, doc_bytes, doc_splits, eval_split)
            if (not mirror_hold_from_oof) and hold_stage2_bpb < winning_hold_bpb - 1e-4:
                winning_ptr = ptr_stage2
                winning_ptr_name = "stage2_wolpert_oos"
                winning_hold_bpb = hold_stage2_bpb

    wol_wall = time.perf_counter() - t_wol0

    # =========================================================================
    # STAGE 3: `RenderCopyV2` Holdout Split Fit (`24` docs) & Gate (`24` docs)
    # =========================================================================
    t_rc0 = time.perf_counter()
    rc_info = {"enabled": False}
    winning_bonus_sd = None
    rem_rc = _sync_remaining_seconds(deadline, device, use_ddp, world, rank)
    hold_valid_docs = [d for d in range(n_docs) if doc_splits[d] == eval_split and doc_bytes[d] > 0]

    if enable_rendercopy and (not smoke_mode) and len(hold_valid_docs) >= 6 and rem_rc >= 30.0:
        hold_rank_map = {d: idx for idx, d in enumerate(hold_valid_docs)}
        rc_samples = [[], []]
        with torch.no_grad():
            for w in local_wins:
                if w["split"] != eval_split or len(w["rc_p"]) == 0:
                    continue
                d = w["doc_idx"]
                if d not in hold_rank_map:
                    continue
                part = hold_rank_map[d] % 2  # 0 = fit (24 docs), 1 = gate (24 docs)
                ens_keep = w["ens_keep"].to(device=device, dtype=torch.float32)

                if winning_ptr is not None and w["call_in_keep"].numel() > 0:
                    seq = w["y_t"].to(device=device)
                    h_cat = w["h_cat_cpu"].to(device=device, dtype=torch.float32)
                    all_ix = w["all_ix_t"].to(device=device)
                    call_in_keep = w["call_in_keep"].to(device=device)
                    work_keep = ens_keep.clone()
                    state = winning_ptr.prepare(seq, h_cat, sids)
                    for s0 in range(0, int(all_ix.numel()), 256):
                        sl = slice(s0, min(int(all_ix.numel()), s0 + 256))
                        work_keep[call_in_keep[sl]] = winning_ptr(
                            seq, h_cat, all_ix[sl], work_keep.index_select(0, call_in_keep[sl]), state
                        )
                else:
                    work_keep = ens_keep

                rc_in_keep = w["rc_in_keep"].to(device=device)
                lg_rc = work_keep.index_select(0, rc_in_keep)
                y_dev = w["y_t"].to(device=device)
                p_dev = torch.from_numpy(w["rc_p"]).to(device=device, dtype=torch.long)

                for i0 in range(0, len(w["rc_p"]), 512):
                    slc = slice(i0, min(len(w["rc_p"]), i0 + 512))
                    ck = torch.from_numpy(w["rc_c"][slc]).to(device=device, dtype=torch.long)
                    fk = torch.from_numpy(w["rc_f"][slc]).to(device=device, dtype=torch.float32)
                    lg_c = lg_rc[slc]
                    g_feat, lse, _ = RC.enrich(lg_c, ck, fk)
                    tgt = y_dev.index_select(0, p_dev[slc] + 1).unsqueeze(1)
                    ll = lg_c.gather(1, tgt) - lse
                    hit = (ck == tgt) & (fk[:, :, 0] != 0)
                    rc_samples[part].append((g_feat.cpu(), ll.cpu(), hit.cpu()))

        def _cat_rows(rows):
            return tuple(torch.cat(v, dim=0) for v in zip(*rows)) if rows else None

        local_pkg = (_cat_rows(rc_samples[0]), _cat_rows(rc_samples[1]))
        all_pkgs = [None] * world
        if use_ddp and world > 1:
            dist.all_gather_object(all_pkgs, local_pkg)
        else:
            all_pkgs = [local_pkg]

        if rank == 0:
            tr_rc = _cat_rows([p[0] for p in all_pkgs if p[0] is not None])
            va_rc = _cat_rows([p[1] for p in all_pkgs if p[1] is not None])
            val_rc_bytes = float(sum(doc_bytes[d] for idx, d in enumerate(hold_valid_docs) if idx % 2 == 1))
            if tr_rc is not None and va_rc is not None and val_rc_bytes > 0.0 and len(tr_rc[0]) >= 16:
                torch.manual_seed(20261202)
                net = RC.Bonus().to(device=device, dtype=torch.float32)
                opt_rc = torch.optim.AdamW(net.parameters(), lr=6e-3, weight_decay=0.01)
                data = tuple(v.to(device=device) for v in tr_rc)
                valid = tuple(v.to(device=device) for v in va_rc)

                def _rc_cost(features, ll, hit):
                    b = net(features)
                    return torch.log1p(torch.exp(b).sum(1)) - torch.log1p(
                        (torch.exp((b - ll).clamp(max=50.0)) * hit).sum(1)
                    )

                g_rc = torch.Generator(device=device).manual_seed(20261203)
                with torch.enable_grad():
                    for _ in range(320):
                        bsz = min(512, len(data[0]))
                        ind = torch.randint(0, len(data[0]), (bsz,), generator=g_rc, device=device)
                        loss_rc = _rc_cost(*(v.index_select(0, ind) for v in data)).mean()
                        opt_rc.zero_grad(set_to_none=True)
                        loss_rc.backward()
                        opt_rc.step()

                net.eval()
                with torch.no_grad():
                    gain_nats = -sum(
                        _rc_cost(*(v[i : i + 1024] for v in valid)).sum().item()
                        for i in range(0, len(valid[0]), 1024)
                    )
                val_gain_bpb = gain_nats / (val_rc_bytes * math.log(2.0))
                if val_gain_bpb >= 0.0004:
                    winning_bonus_sd = {k: v.detach().cpu().tolist() for k, v in net.state_dict().items()}
                    rc_info = {
                        "enabled": True,
                        "val_gain_bpb": round(val_gain_bpb, 6),
                        "fit_positions": int(len(data[0])),
                        "val_positions": int(len(valid[0])),
                    }
                else:
                    rc_info = {
                        "enabled": False,
                        "val_gain_bpb": round(val_gain_bpb, 6),
                        "fit_positions": int(len(data[0])),
                        "val_positions": int(len(valid[0])),
                    }

        bcast_rc = [winning_bonus_sd, rc_info]
        if use_ddp and world > 1:
            dist.broadcast_object_list(bcast_rc, src=0)
        winning_bonus_sd, rc_info = bcast_rc[0], bcast_rc[1]

    rc_wall = time.perf_counter() - t_rc0

    # Free cached window tensors before end-to-end causality self-test
    local_wins.clear()

    # =========================================================================
    # END-TO-END MULTI-DOC CAUSALITY SELF-TEST (`max_diff <= 1e-4`)
    # =========================================================================
    causal_diff = 0.0
    if rank == 0:
        runner_chk = M.EnsembleRunner(
            models=models,
            tok=ctok,
            device=device,
            context=seq_len,
            member_dyn_cfgs=chosen_dyn_cfgs,
            member_fishers=fishers_dev,
            ens_temps=ens_temps,
            ens_weights=ens_weights,
            pointer=winning_ptr,
            bonus_sd=winning_bonus_sd,
        )
        g_chk = torch.Generator().manual_seed(424242)
        max_chunk = max([int(dc.get("chunk", 256)) for dc in chosen_dyn_cfgs] + [256])
        T_chk = min(int(seq_len), max(max_chunk * 2 + 73, 384))
        x = torch.randint(0, max(2, V - 16), (1, T_chk), generator=g_chk, dtype=torch.long)
        # Inject multi-doc + structured agentic tags before AND after `cut`
        if T_chk >= 128:
            x[0, 0] = int(sids["bos"]) if int(sids["bos"]) >= 0 else x[0, 0]
            if int(sids["resp_en"]) >= 0 and int(sids["resp_ex"]) >= 0:
                x[0, 8] = int(sids["resp_en"])
                x[0, 24] = int(sids["resp_ex"])
            x[0, T_chk // 3] = eos_id
            if int(sids["call_en"]) >= 0:
                x[0, T_chk // 3 + 6] = int(sids["call_en"])
        cut = T_chk // 2 + 13
        y_pert = x.clone()
        y_pert[:, cut:] = torch.randint(0, max(2, V - 16), (1, T_chk - cut), generator=g_chk, dtype=torch.long)
        if T_chk - cut > 12:
            y_pert[0, cut + 3] = eos_id
            if int(sids["call_en"]) >= 0:
                y_pert[0, cut + 7] = int(sids["call_en"])
        l1 = runner_chk.logits(x)[:, :cut]
        l2 = runner_chk.logits(y_pert)[:, :cut]
        causal_diff = float((l1 - l2).abs().max().item())

    chk_t = torch.tensor([causal_diff], dtype=torch.float64, device=device)
    if use_ddp and world > 1:
        dist.broadcast(chk_t, src=0)
    causal_diff = float(chk_t.item())

    fallback_reason = None
    if math.isnan(causal_diff) or causal_diff > 1e-4:
        # Strip TTA & bonus first, re-test pointer; if still > 1e-4, strip pointer too
        chosen_dyn_cfgs = [{"enabled": False} for _ in range(K)]
        winning_bonus_sd = None
        rc_info["enabled"] = False
        fallback_reason = f"stripped_tta_bonus_causal_diff_{causal_diff:.3e}"
        if rank == 0 and winning_ptr is not None:
            runner_chk2 = M.EnsembleRunner(
                models=models,
                tok=ctok,
                device=device,
                context=seq_len,
                member_dyn_cfgs=chosen_dyn_cfgs,
                member_fishers=fishers_dev,
                ens_temps=ens_temps,
                ens_weights=ens_weights,
                pointer=winning_ptr,
                bonus_sd=None,
            )
            l1b = runner_chk2.logits(x)[:, :cut]
            l2b = runner_chk2.logits(y_pert)[:, :cut]
            causal_diff = float((l1b - l2b).abs().max().item())
        chk_t2 = torch.tensor([causal_diff], dtype=torch.float64, device=device)
        if use_ddp and world > 1:
            dist.broadcast(chk_t2, src=0)
        causal_diff = float(chk_t2.item())
        if math.isnan(causal_diff) or causal_diff > 1e-4:
            winning_ptr = None
            winning_ptr_name = "none_causality_fallback"
            fallback_reason = f"stripped_all_causal_diff_{causal_diff:.3e}"

    summary = {
        "status": "ok" if fallback_reason is None else fallback_reason,
        "K": K,
        "unseen_oof_docs": int((doc_splits == 0).sum()),
        "unseen_holdout_docs": 0 if mirror_hold_from_oof else int((doc_splits == 1).sum()),
        "total_unseen_windows": len(all_wins),
        "member_dyn_cfgs": chosen_dyn_cfgs,
        "member_ttt_reports": member_ttt_reports,
        "ens_temps": ens_temps,
        "ens_weights": ens_weights,
        "oof_ens_noptr_bpb": round(oof_ens_noptr_bpb, 6),
        "holdout_noptr_bpb": round(hold_noptr_bpb, 6),
        "holdout_stage1_ptr_bpb": round(hold_stage1_bpb, 6) if hold_stage1_bpb is not None else None,
        "holdout_stage2_wolpert_ptr_bpb": round(hold_stage2_bpb, 6) if hold_stage2_bpb is not None else None,
        "winning_pointer": winning_ptr_name,
        "winning_holdout_ptr_bpb": round(winning_hold_bpb, 6),
        "stage1_pointer_fit": stage1_info,
        "rendercopy": rc_info,
        "causal_max_diff": causal_diff,
        "wall_breakdown_s": {
            "stage1_ptr": stage1_info.get("wall_s", 0.0),
            "lpt_cache": round(cache_wall, 2),
            "stage2a_ttt": round(ttt_wall, 2),
            "stage2b_ens_weights": round(ens_wall, 2),
            "stage2c_wolpert": round(wol_wall, 2),
            "stage3_rendercopy": round(rc_wall, 2),
            "total": round(time.perf_counter() - t_start, 2),
        },
    }
    return summary, winning_ptr, winning_bonus_sd
