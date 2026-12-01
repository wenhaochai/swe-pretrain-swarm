"""In-Clock Sequential Post-Backbone Fitting for `SessionPointerV2`, `RenderCopyV2`, and `CorpusPPM`.

All fitting runs strictly inside `clock.start() ... clock.stop()` and strictly on non-holdout `--data/train`
sessions (`d not in holdout_set`), leaving `holdout_set` 100% untouched for unseen-repo calibration & ablation.

Sequential residual training prevents copy double-counting:
  1. Fit `SessionPointerV2` (`pointer.SessionPointer`) on `(h_static, logits_base)` over `<tool_call>` positions.
  2. Fit `RenderCopyV2` (`rendercopy.Bonus`) on post-Pointer `<tool_call>` logits via exact O(K) full-vocab NLL.
  3. Build `CorpusPPM` (`corpus_ppm.build_corpus_ppm`) on resolved non-holdout sessions and fit `CorpusPPMGate`
     on post-(Pointer + RenderCopy) `<tool_call>` logits via exact O(K) full-vocab NLL.
"""
import math
import time
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import corpus_ppm
import model as M
import pointer
import rendercopy


def exact_sparse_bonus_loss(
    b: torch.Tensor,
    lp: torch.Tensor,
    good: torch.Tensor,
    tgt_slot: torch.Tensor,
    lp_tgt: torch.Tensor,
) -> torch.Tensor:
    """Exact full-vocabulary cross-entropy after `logits[z, c] = lse + logaddexp(lp, b)` in O(K) time/memory.

    Requires valid candidate slots (`good[i, :]`) in each row `i` to have distinct token IDs (guaranteed by
    `rendercopy.candidates` dict keys and `corpus_ppm.CorpusPPMTable.query` `dup3` deduplication).
    """
    n_rows = b.shape[0]
    if n_rows == 0:
        return b.sum() * 0.0
    b_masked = b.masked_fill(~good, float("-inf"))
    zeros = torch.zeros((n_rows, 1), dtype=torch.float32, device=b.device)
    log_z = torch.logsumexp(torch.cat([zeros, b_masked], dim=1), dim=1)
    has_hit = tgt_slot >= 0
    safe_slot = tgt_slot.clamp_min(0).unsqueeze(1)
    lp_hit = lp.gather(1, safe_slot).squeeze(1)
    b_hit = b.gather(1, safe_slot).squeeze(1)
    new_lp_tgt = torch.where(has_hit, torch.logaddexp(lp_hit, b_hit), lp_tgt)
    return (log_z - new_lp_tgt).mean()


def _select_tc_windows(
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    meta,
    holdout_set: set,
    max_win_len: int,
    n_needed: int,
    seed: int,
):
    """Samples non-holdout `(lo, hi)` session slices rich in `<tool_call>` tokens (`cats` in {5, 6, 7})."""
    n_docs = len(offs)
    hold = set(int(x) for x in holdout_set)
    res_arr = meta[0] if (meta is not None and len(meta) >= 1 and meta[0] is not None) else None

    pref, fallback = [], []
    for d in range(n_docs):
        if d in hold:
            continue
        lo, hi = int(offs[d, 0]), int(offs[d, 1])
        if hi - lo < 32:
            continue
        if res_arr is not None and len(res_arr) == n_docs and int(res_arr[d]) == 1:
            pref.append(d)
        else:
            fallback.append(d)
    pool = pref if len(pref) >= max(8, n_needed) else (pref + fallback)
    if not pool:
        pool = [d for d in range(n_docs) if int(offs[d, 1]) - int(offs[d, 0]) >= 8]
    if not pool:
        return []

    rng = np.random.default_rng((seed, 51515))
    order = rng.permutation(len(pool))
    windows = []
    for idx in order:
        d = pool[int(idx)]
        lo, hi = int(offs[d, 0]), int(offs[d, 1])
        L = hi - lo
        c_seg = cats_mmap[lo + 1:hi]
        tc_pos = np.flatnonzero((c_seg == 5) | (c_seg == 6) | (c_seg == 7))
        if len(tc_pos) < 4:
            continue
        if L <= max_win_len:
            w_lo, w_hi = lo, hi
        else:
            # Anchor window so a dense `<tool_call>` region sits in the second half with full prefix context
            anchor = int(tc_pos[int(rng.integers(len(tc_pos) // 3, len(tc_pos)))])
            w_hi = min(hi, lo + max(max_win_len, anchor + min(2048, max_win_len // 4)))
            w_lo = max(lo, w_hi - max_win_len)
            w_hi = min(hi, w_lo + max_win_len)
        c_win = cats_mmap[w_lo + 1:w_hi]
        if int(np.sum((c_win == 5) | (c_win == 6) | (c_win == 7))) < 4:
            continue
        windows.append((w_lo, w_hi))
        if len(windows) >= n_needed:
            break

    if not windows and pool:
        d0 = pool[0]
        lo, hi = int(offs[d0, 0]), int(offs[d0, 1])
        windows.append((lo, min(hi, lo + max_win_len)))
    windows.sort(key=lambda w: w[1] - w[0], reverse=True)
    return windows


@torch.no_grad()
def _forward_static_window(model, ids_1d: torch.Tensor, rope_cos, rope_sin, eos_id: int, eot_id: int):
    ids_2d = ids_1d.unsqueeze(0)
    cu, _, pos_ids, dk = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
    cos = rope_cos.index_select(0, pos_ids)
    sin = rope_sin.index_select(0, pos_ids)
    lp = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
    sl = (~dk) | (ids_1d == eot_id) if eot_id >= 0 else (~dk)
    h = model.hidden(ids_1d, cos, sin, dk, cu, max(1, int(ids_1d.numel())), log_pos=lp, sink_local=sl)
    W = model.lm_head.weight.to(h.dtype)
    logits = torch.empty((h.shape[0], W.shape[0]), dtype=torch.float32, device=h.device)
    for a in range(0, h.shape[0], 4096):
        b = min(a + 4096, h.shape[0])
        logits[a:b] = (h[a:b] @ W.t()).float()
    return h, logits


def fit_post_backbone_modules(
    model,
    ctok,
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    meta,
    holdout_set: set,
    canon_lut: np.ndarray,
    seed: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    smoke_mode: bool = False,
    enable_pointer: bool = True,
    enable_rendercopy: bool = True,
    enable_ppm: bool = True,
):
    """Fits `SessionPointerV2`, `RenderCopyV2.Bonus`, and `CorpusPPM` + `CorpusPPMGate` strictly in-clock."""
    t_start = time.perf_counter()
    model.eval()
    seq_len = int(model.c["seq_len"])
    eos_id = int(model.c["eos_id"])
    eot_tok = ctok.token_to_id("<|eot_id|>")
    eot_id = -1 if eot_tok is None else int(eot_tok)
    starts = getattr(ctok, "special_tokens", None) or {}
    tc_enter = int(starts.get("<tool_call>", -2))
    tc_leave = int(starts.get("</tool_call>", -2))
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = M.rope_tables(seq_len, r_dim, model.c["rope_theta"], device)

    fit_stats = {}

    # -------------------------------------------------------------------------
    # 1. Fit `SessionPointerV2` (`pointer.SessionPointer`)
    # -------------------------------------------------------------------------
    ptr_mod = None
    if enable_pointer and tc_enter >= 0 and tc_leave >= 0:
        t_p0 = time.perf_counter()
        p_keys, p_emit, p_zones = pointer.tables(ctok, canon_lut)
        ptr_mod = pointer.SessionPointer(int(model.c["hidden"]), p_keys, p_emit, p_zones).to(device)

        win_len_ptr = min(seq_len, 512 if smoke_mode else 16384)
        wins_per_rank = 2 if smoke_mode else 32
        max_q_ptr = 96 if smoke_mode else 1152
        n_steps_ptr = 5 if smoke_mode else 200

        all_ptr_wins = _select_tc_windows(
            toks, cats_mmap, offs, meta, holdout_set,
            max_win_len=win_len_ptr,
            n_needed=max(world, wins_per_rank * world),
            seed=seed + 101,
        )
        my_ptr_wins = all_ptr_wins[rank::world] if all_ptr_wins else []
        if not my_ptr_wins and all_ptr_wins:
            my_ptr_wins = [all_ptr_wins[0]]

        cached_ptr = []
        rng_q = np.random.default_rng((seed, 202, rank))
        with torch.no_grad():
            for w_lo, w_hi in my_ptr_wins:
                seg_np = np.asarray(toks[w_lo:w_hi], dtype=np.int64)
                if len(seg_np) < 8:
                    continue
                ids_w = torch.from_numpy(seg_np).to(device=device, dtype=torch.long)
                q_all = pointer.call_positions(ids_w[:-1], tc_enter, tc_leave, eot_id, eos_id=eos_id)
                if q_all.numel() > 0 and eos_id >= 0:
                    q_all = q_all[ids_w[q_all + 1] != eos_id]
                if q_all.numel() == 0:
                    continue
                if q_all.numel() > max_q_ptr:
                    sel_np = np.sort(rng_q.choice(int(q_all.numel()), size=max_q_ptr, replace=False))
                    q_sel = q_all[torch.from_numpy(sel_np).to(device=device, dtype=torch.long)]
                else:
                    q_sel = q_all
                h_w, logits_w = _forward_static_window(model, ids_w, rope_cos, rope_sin, eos_id, eot_id)
                lm_q = logits_w.index_select(0, q_sel).detach()
                tgt_q = ids_w.index_select(0, q_sel + 1)
                del logits_w
                # Keep h_w in BF16 on CUDA (or FP32 on CPU) to bound cache memory to ~1.2 GB/rank
                cached_ptr.append((ids_w, h_w.detach(), q_sel, lm_q, tgt_q))

        tot_wins_t = torch.tensor([len(cached_ptr)], dtype=torch.long, device=device)
        if use_ddp:
            dist.all_reduce(tot_wins_t, op=dist.ReduceOp.SUM)
        if int(tot_wins_t.item()) > 0:
            ptr_params = [p for p in ptr_mod.parameters() if p.requires_grad]
            # Broadcast initial params from rank 0 so all ranks start bit-identical
            if use_ddp:
                for p in ptr_params:
                    dist.broadcast(p.data, src=0)
            opt_ptr = torch.optim.AdamW(ptr_params, lr=2.5e-3, betas=(0.9, 0.98), eps=1e-8, weight_decay=1e-4)
            init_loss_sum = 0.0
            final_loss_sum = 0.0
            n_batch_w = 1 if smoke_mode else 2
            for st_i in range(n_steps_ptr):
                prog = st_i / float(max(1, n_steps_ptr - 1))
                lr_p = 1.5e-4 + 0.5 * (2.5e-3 - 1.5e-4) * (1.0 + math.cos(math.pi * prog))
                for g in opt_ptr.param_groups:
                    g["lr"] = lr_p
                opt_ptr.zero_grad(set_to_none=False)
                for p in ptr_params:
                    if p.grad is not None:
                        p.grad.zero_()

                step_loss_val = torch.zeros(2, dtype=torch.float64, device=device)
                if cached_ptr:
                    loss_acc = None
                    for b_i in range(min(n_batch_w, len(cached_ptr))):
                        w_idx = (st_i * n_batch_w + b_i) % len(cached_ptr)
                        ids_w, h_w, q_sel, lm_q, tgt_q = cached_ptr[w_idx]
                        st_prep = ptr_mod.prepare(ids_w, h_w, eos_id=eos_id)
                        nll_ptr, nll_base = ptr_mod(ids_w, h_w, q_sel, lm_q, st_prep, target=tgt_q)
                        l_m = nll_ptr.mean()
                        loss_acc = l_m if loss_acc is None else (loss_acc + l_m)
                        step_loss_val[0] += float(nll_ptr.detach().double().sum().item())
                        step_loss_val[1] += float(nll_ptr.numel())
                    (loss_acc / float(min(n_batch_w, len(cached_ptr)))).backward()
                else:
                    # Dummy zero-grad touch so all_reduce always has initialized grad tensors
                    for p in ptr_params:
                        p.grad = torch.zeros_like(p)

                if use_ddp:
                    for p in ptr_params:
                        if p.grad is None:
                            p.grad = torch.zeros_like(p)
                        dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
                    dist.all_reduce(step_loss_val, op=dist.ReduceOp.SUM)

                torch.nn.utils.clip_grad_norm_(ptr_params, 1.0)
                opt_ptr.step()

                mean_l = float(step_loss_val[0].item() / max(1.0, step_loss_val[1].item()))
                if st_i == 0:
                    init_loss_sum = mean_l
                if st_i == n_steps_ptr - 1:
                    final_loss_sum = mean_l

            ptr_mod.eval()
            fit_stats["pointer"] = {
                "wins_global": int(tot_wins_t.item()),
                "steps": n_steps_ptr,
                "init_nll": round(init_loss_sum, 5),
                "final_nll": round(final_loss_sum, 5),
                "fit_s": round(time.perf_counter() - t_p0, 2),
            }
        else:
            ptr_mod = None
            fit_stats["pointer"] = {"status": "no_tc_windows"}
        del cached_ptr
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # 2. Build `CorpusPPM` on rank 0 (or replicated CPU/GPU) & broadcast table
    # -------------------------------------------------------------------------
    ppm_pkg = None
    ppm_table = None
    if enable_ppm and tc_enter >= 0 and tc_leave >= 0:
        t_c0 = time.perf_counter()
        if rank == 0:
            ppm_pkg = corpus_ppm.build_corpus_ppm(
                toks, cats_mmap, offs, meta, holdout_set,
                eos_id=eos_id, seed=seed + 303, device=device, smoke_mode=smoke_mode,
            )
        if use_ddp:
            obj_list = [ppm_pkg]
            dist.broadcast_object_list(obj_list, src=0)
            ppm_pkg = obj_list[0]
        if ppm_pkg is not None and int(ppm_pkg["keys"].numel()) > 0:
            ppm_table = corpus_ppm.CorpusPPMTable(ppm_pkg, device)
            fit_stats["corpus_ppm_build"] = dict(ppm_pkg.get("stats", {}))
        else:
            ppm_pkg = None
            ppm_table = None
            fit_stats["corpus_ppm_build"] = {"n_keys": 0, "build_s": round(time.perf_counter() - t_c0, 2)}

    # -------------------------------------------------------------------------
    # 3. Shared Non-Holdout Feature Extraction & Exact-CE Fitting for
    #    `RenderCopyV2.Bonus` -> `CorpusPPMGate`
    # -------------------------------------------------------------------------
    rc_mod = None
    ppm_gate = None
    need_rc = bool(enable_rendercopy and tc_enter >= 0)
    need_ppm = bool(ppm_table is not None and ppm_table.n_keys > 0)

    if need_rc or need_ppm:
        t_r0 = time.perf_counter()
        win_len_rc = min(seq_len, 512 if smoke_mode else 16384)
        wins_rc_per_rank = 2 if smoke_mode else 20
        all_rc_wins = _select_tc_windows(
            toks, cats_mmap, offs, meta, holdout_set,
            max_win_len=win_len_rc,
            n_needed=max(world, wins_rc_per_rank * world),
            seed=seed + 404,
        )
        my_rc_wins = all_rc_wins[rank::world] if all_rc_wins else []
        if not my_rc_wins and all_rc_wins:
            my_rc_wins = [all_rc_wins[0]]

        # Cache per-window `(ids_list, ids_w, logits_after_ptr)` once so RenderCopy AND CorpusPPMGate share 100% of trunk work!
        rc_win_cache = []
        rc_ff_list, rc_lp_list, rc_good_list, rc_slot_list, rc_lptgt_list = [], [], [], [], []
        with torch.no_grad():
            for w_lo, w_hi in my_rc_wins:
                seg_np = np.asarray(toks[w_lo:w_hi], dtype=np.int64)
                if len(seg_np) < 8:
                    continue
                ids_list = seg_np.tolist()
                ids_w = torch.from_numpy(seg_np).to(device=device, dtype=torch.long)
                h_w, logits_w = _forward_static_window(model, ids_w, rope_cos, rope_sin, eos_id, eot_id)

                # Apply `SessionPointerV2` first so downstream gates learn ONLY residual bonuses
                if ptr_mod is not None:
                    q_ptr = pointer.call_positions(ids_w[:-1], tc_enter, tc_leave, eot_id, eos_id=eos_id)
                    if q_ptr.numel() > 0:
                        st_p = ptr_mod.prepare(ids_w, h_w, eos_id=eos_id)
                        for a in range(0, int(q_ptr.numel()), 512):
                            qp = q_ptr[a:a + 512]
                            logits_w[qp] = ptr_mod(ids_w, h_w, qp, logits_w.index_select(0, qp), st_p)
                del h_w

                if need_rc:
                    pos_np, cc_np, ff_np = rendercopy.candidates(ids_list, ctok, eos_id=eos_id)
                    if len(pos_np) > 0:
                        valid_p = pos_np < (len(seg_np) - 1)
                        if eos_id >= 0:
                            valid_p = valid_p & (seg_np[np.minimum(pos_np + 1, len(seg_np) - 1)] != eos_id)
                        pos_np = pos_np[valid_p]
                        cc_np = cc_np[valid_p]
                        ff_np = ff_np[valid_p]
                    if len(pos_np) > 0:
                        z_t = torch.from_numpy(pos_np).to(device=device, dtype=torch.long)
                        c_t = torch.from_numpy(cc_np).to(device=device, dtype=torch.long)
                        f_t = torch.from_numpy(ff_np).to(device=device, dtype=torch.float32)
                        rows = logits_w.index_select(0, z_t)
                        ff_e, lse_e, lp_e = rendercopy.enrich(rows, c_t, f_t)
                        tgt_t = ids_w.index_select(0, z_t + 1)
                        lp_tgt_e = rows.gather(1, tgt_t[:, None]).squeeze(1) - lse_e.squeeze(1)
                        good_e = f_t[:, :, 0] > 0.0
                        hit_m = (c_t == tgt_t[:, None]) & good_e
                        has_h = hit_m.any(dim=1)
                        slot_e = torch.where(has_h, hit_m.to(torch.int64).argmax(dim=1), torch.full_like(tgt_t, -1))
                        rc_ff_list.append(ff_e.detach())
                        rc_lp_list.append(lp_e.detach())
                        rc_good_list.append(good_e.detach())
                        rc_slot_list.append(slot_e.detach())
                        rc_lptgt_list.append(lp_tgt_e.detach())

                if need_ppm:
                    # Keep CPU/GPU compact `<tool_call>` rows if needed for CorpusPPMGate
                    rc_win_cache.append((ids_list, ids_w, logits_w))
                else:
                    del logits_w

        if need_rc:
            rc_mod = rendercopy.Bonus().to(device)
            rc_params = list(rc_mod.parameters())
            if use_ddp:
                for p in rc_params:
                    dist.broadcast(p.data, src=0)
            n_rc_local = sum(int(x.shape[0]) for x in rc_ff_list)
            n_rc_glob = torch.tensor([n_rc_local], dtype=torch.long, device=device)
            if use_ddp:
                dist.all_reduce(n_rc_glob, op=dist.ReduceOp.SUM)

            if int(n_rc_glob.item()) >= (8 if smoke_mode else 64):
                ff_all = torch.cat(rc_ff_list, dim=0) if rc_ff_list else None
                lp_all = torch.cat(rc_lp_list, dim=0) if rc_lp_list else None
                gd_all = torch.cat(rc_good_list, dim=0) if rc_good_list else None
                sl_all = torch.cat(rc_slot_list, dim=0) if rc_slot_list else None
                lt_all = torch.cat(rc_lptgt_list, dim=0) if rc_lptgt_list else None

                opt_rc = torch.optim.AdamW(rc_params, lr=8e-3, betas=(0.9, 0.99), weight_decay=1e-4)
                rc_steps = 12 if smoke_mode else 240
                rc_init_l, rc_final_l = 0.0, 0.0
                for st_i in range(rc_steps):
                    prog = st_i / float(max(1, rc_steps - 1))
                    lr_c = 5e-4 + 0.5 * (8e-3 - 5e-4) * (1.0 + math.cos(math.pi * prog))
                    for g in opt_rc.param_groups:
                        g["lr"] = lr_c
                    opt_rc.zero_grad(set_to_none=False)
                    l_stat = torch.zeros(2, dtype=torch.float64, device=device)
                    if ff_all is not None and ff_all.shape[0] > 0:
                        b_pred = rc_mod(ff_all)
                        loss_rc = exact_sparse_bonus_loss(b_pred, lp_all, gd_all, sl_all, lt_all)
                        loss_rc.backward()
                        l_stat[0] = float(loss_rc.detach().item()) * ff_all.shape[0]
                        l_stat[1] = float(ff_all.shape[0])
                    else:
                        for p in rc_params:
                            p.grad = torch.zeros_like(p)
                    if use_ddp:
                        for p in rc_params:
                            if p.grad is None:
                                p.grad = torch.zeros_like(p)
                            dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
                        dist.all_reduce(l_stat, op=dist.ReduceOp.SUM)
                    torch.nn.utils.clip_grad_norm_(rc_params, 1.0)
                    opt_rc.step()
                    ml = float(l_stat[0].item() / max(1.0, l_stat[1].item()))
                    if st_i == 0:
                        rc_init_l = ml
                    if st_i == rc_steps - 1:
                        rc_final_l = ml
                rc_mod.eval()
                fit_stats["rendercopy"] = {
                    "rows_global": int(n_rc_glob.item()),
                    "steps": rc_steps,
                    "init_nll": round(rc_init_l, 5),
                    "final_nll": round(rc_final_l, 5),
                    "fit_s": round(time.perf_counter() - t_r0, 2),
                }
            else:
                rc_mod = None
                fit_stats["rendercopy"] = {"status": "insufficient_rows", "rows_global": int(n_rc_glob.item())}
            del rc_ff_list, rc_lp_list, rc_good_list, rc_slot_list, rc_lptgt_list

        # Now fit `CorpusPPMGate` on post-(Pointer + RenderCopy) `<tool_call>` logits
        if need_ppm:
            t_g0 = time.perf_counter()
            ppm_ff_list, ppm_lp_list, ppm_good_list, ppm_slot_list, ppm_lptgt_list = [], [], [], [], []
            with torch.no_grad():
                for ids_list, ids_w, logits_w in rc_win_cache:
                    if rc_mod is not None:
                        rendercopy.apply_bonus(ids_list, ctok, logits_w, rc_mod, eos_id=eos_id)
                    q_tc = pointer.call_positions(ids_w[:-1], tc_enter, tc_leave, eot_id, eos_id=eos_id)
                    if q_tc.numel() > 0 and eos_id >= 0:
                        q_tc = q_tc[ids_w[q_tc + 1] != eos_id]
                    if q_tc.numel() == 0:
                        continue
                    q_out, c_all, feats = ppm_table.query(ids_w, q_tc, eos_id=eos_id)
                    if q_out.numel() == 0:
                        continue
                    rows = logits_w.index_select(0, q_out)
                    ff_p, lse_p, lp_p = corpus_ppm.enrich_ppm(rows, c_all, feats)
                    tgt_p = ids_w.index_select(0, q_out + 1)
                    lp_tgt_p = rows.gather(1, tgt_p[:, None]).squeeze(1) - lse_p.squeeze(1)
                    good_p = feats[:, :, 0] > 0.0
                    hit_p = (c_all == tgt_p[:, None]) & good_p
                    has_hp = hit_p.any(dim=1)
                    slot_p = torch.where(has_hp, hit_p.to(torch.int64).argmax(dim=1), torch.full_like(tgt_p, -1))
                    ppm_ff_list.append(ff_p.detach())
                    ppm_lp_list.append(lp_p.detach())
                    ppm_good_list.append(good_p.detach())
                    ppm_slot_list.append(slot_p.detach())
                    ppm_lptgt_list.append(lp_tgt_p.detach())
            rc_win_cache.clear()

            ppm_gate = corpus_ppm.CorpusPPMGate().to(device)
            g_params = list(ppm_gate.parameters())
            if use_ddp:
                for p in g_params:
                    dist.broadcast(p.data, src=0)
            n_ppm_local = sum(int(x.shape[0]) for x in ppm_ff_list)
            n_ppm_glob = torch.tensor([n_ppm_local], dtype=torch.long, device=device)
            if use_ddp:
                dist.all_reduce(n_ppm_glob, op=dist.ReduceOp.SUM)

            if int(n_ppm_glob.item()) >= (4 if smoke_mode else 64):
                p_ff = torch.cat(ppm_ff_list, dim=0) if ppm_ff_list else None
                p_lp = torch.cat(ppm_lp_list, dim=0) if ppm_lp_list else None
                p_gd = torch.cat(ppm_good_list, dim=0) if ppm_good_list else None
                p_sl = torch.cat(ppm_slot_list, dim=0) if ppm_slot_list else None
                p_lt = torch.cat(ppm_lptgt_list, dim=0) if ppm_lptgt_list else None

                opt_g = torch.optim.AdamW(g_params, lr=8e-3, betas=(0.9, 0.99), weight_decay=1e-4)
                g_steps = 12 if smoke_mode else 220
                g_init_l, g_final_l = 0.0, 0.0
                for st_i in range(g_steps):
                    prog = st_i / float(max(1, g_steps - 1))
                    lr_c = 5e-4 + 0.5 * (8e-3 - 5e-4) * (1.0 + math.cos(math.pi * prog))
                    for g in opt_g.param_groups:
                        g["lr"] = lr_c
                    opt_g.zero_grad(set_to_none=False)
                    l_stat = torch.zeros(2, dtype=torch.float64, device=device)
                    if p_ff is not None and p_ff.shape[0] > 0:
                        b_pred = ppm_gate(p_ff)
                        loss_g = exact_sparse_bonus_loss(b_pred, p_lp, p_gd, p_sl, p_lt)
                        loss_g.backward()
                        l_stat[0] = float(loss_g.detach().item()) * p_ff.shape[0]
                        l_stat[1] = float(p_ff.shape[0])
                    else:
                        for p in g_params:
                            p.grad = torch.zeros_like(p)
                    if use_ddp:
                        for p in g_params:
                            if p.grad is None:
                                p.grad = torch.zeros_like(p)
                            dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
                        dist.all_reduce(l_stat, op=dist.ReduceOp.SUM)
                    torch.nn.utils.clip_grad_norm_(g_params, 1.0)
                    opt_g.step()
                    ml = float(l_stat[0].item() / max(1.0, l_stat[1].item()))
                    if st_i == 0:
                        g_init_l = ml
                    if st_i == g_steps - 1:
                        g_final_l = ml
                ppm_gate.eval()
                fit_stats["corpus_ppm_gate"] = {
                    "rows_global": int(n_ppm_glob.item()),
                    "steps": g_steps,
                    "init_nll": round(g_init_l, 5),
                    "final_nll": round(g_final_l, 5),
                    "fit_s": round(time.perf_counter() - t_g0, 2),
                }
            else:
                ppm_gate = None
                ppm_table = None
                ppm_pkg = None
                fit_stats["corpus_ppm_gate"] = {"status": "insufficient_rows", "rows_global": int(n_ppm_glob.item())}
            del ppm_ff_list, ppm_lp_list, ppm_good_list, ppm_slot_list, ppm_lptgt_list

    fit_stats["total_fit_s"] = round(time.perf_counter() - t_start, 2)
    return {
        "pointer": ptr_mod,
        "rendercopy": rc_mod,
        "ppm_pkg": ppm_pkg,
        "ppm_table": ppm_table,
        "ppm_gate": ppm_gate,
        "stats": fit_stats,
    }
