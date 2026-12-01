"""Fast Cached-Window 8-GPU DDP Fitter & Exact Unseen-Repo Evaluator for `SessionPointerV2`.

Synthesizes `sr-30/exp01@31f35179` (`cached_windows` pre-extraction + exact all-argument-token `<tool_call>`-gated
sliding-window evaluation) with Wolpert Out-of-Sample (`OOS`) multi-arm selection (`DIGEST_01`):
  1. Pre-extracts frozen trunk states `(ids, qi, h_ptr, m_states)` ONCE per rank across both unseen singleton-repo
     `oos_docs` and `train_docs` (`~1.2s` on 8xH100).
  2. Trains two candidate `SessionPointer` arms in `< 1.0s` total:
     - `pure_oos`: trained 100% from scratch on unseen singleton-repo `oos_docs` (`160` cosine-LR AdamW steps),
       completely immune to multi-epoch trunk confidence inflation on training repos.
     - `warm_oos`: Phase-1 warmstart on `train_docs` (`90` steps) + Phase-2 OOS fine-tuning & gate calibration
       (`set_oos_calibration_mode`) on unseen singleton-repo `oos_docs` (`50 + 36` steps).
  3. Evaluates exact all-argument-token `<tool_call>`-gated sliding-window BPB (`call_positions`, `split(128)`) on
     strictly disjoint unseen singleton-repo `val_docs`, selecting the strictly best of `{pure_oos, warm_oos, base}`.
"""
import copy
import math
import os
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import cuda_kernels as CK
import model as M
from pointer import SessionPointer, call_positions, concat_pointer_views, tables


def _eval_member_window(model: M.MHGAU, rope, ids: torch.Tensor, eos_id: int, et: int):
    cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], eos_id=eos_id)
    cos = rope[0].index_select(0, pos)
    sin = rope[1].index_select(0, pos)
    lp = torch.log1p(pos.float() * (1.0 / 16.0))
    sl = (~dk) | (ids == et) if et >= 0 else (~dk)
    if model.use_mos_ptr:
        h0, h1, log_pi, cand_ids, ptr_logp = model.forward_mos_ptr(
            ids, cos, sin, dk, cu, len(ids), log_pos=lp, sink_local=sl
        )
        return (h0.detach(), h1.detach(), log_pi.detach(), cand_ids.detach(), ptr_logp.detach(), True)
    h0 = model.hidden(ids, cos, sin, dk, cu, len(ids), log_pos=lp, sink_local=sl).detach()
    return (h0, None, None, None, None, False)


def _eval_ensemble_query_logp(member_states, Wh0_list, ens_weights, ix: torch.Tensor) -> torch.Tensor:
    if len(member_states) == 1:
        h0, h1, log_pi, cand_ids, ptr_logp, is_mos = member_states[0]
        Wh0 = Wh0_list[0]
        if is_mos:
            return CK.eval_mos2_ptr4_logits(
                h0.index_select(0, ix),
                h1.index_select(0, ix),
                log_pi.index_select(0, ix),
                cand_ids.index_select(0, ix),
                ptr_logp.index_select(0, ix),
                Wh0,
                chunk=512,
            )
        return F.log_softmax(F.linear(h0.index_select(0, ix).float(), Wh0), dim=-1)

    out_ens = None
    for m_idx, (h0, h1, log_pi, cand_ids, ptr_logp, is_mos) in enumerate(member_states):
        Wh0 = Wh0_list[m_idx]
        if is_mos:
            lp_m = CK.eval_mos2_ptr4_logits(
                h0.index_select(0, ix),
                h1.index_select(0, ix),
                log_pi.index_select(0, ix),
                cand_ids.index_select(0, ix),
                ptr_logp.index_select(0, ix),
                Wh0,
                chunk=512,
            )
        else:
            lp_m = F.log_softmax(F.linear(h0.index_select(0, ix).float(), Wh0), dim=-1)
        lw = math.log(max(1e-8, float(ens_weights[m_idx])))
        lp_m.add_(lw)
        if out_ens is None:
            out_ens = lp_m
        else:
            torch.logaddexp(out_ens, lp_m, out=out_ens)
    return out_ens


def _sync_trainable_grads(head: SessionPointer, world: int):
    trainable = [p for p in head.parameters() if p.requires_grad]
    if not trainable:
        return
    grads = [
        p.grad.flatten() if p.grad is not None else torch.zeros_like(p).flatten()
        for p in trainable
    ]
    flat_g = torch.cat(grads)
    dist.all_reduce(flat_g)
    flat_g.div_(float(world))
    for p, g_s in zip(trainable, flat_g.split([p.numel() for p in trainable])):
        if p.grad is None:
            p.grad = g_s.view_as(p).clone()
        else:
            p.grad.copy_(g_s.view_as(p))


def fit(
    models,
    ctok: M.CopyTikTok,
    toks,
    cats,
    offs: np.ndarray,
    tagger,
    rank: int,
    world: int,
    use_ddp: bool,
    seed: int,
    holdout,
    out: str,
    smoke_mode: bool = False,
    oos_docs=None,
    val_docs_override=None,
    ens_weights=None,
    d_proj: int = 96,
):
    t0 = time.perf_counter()
    model_list = list(models) if isinstance(models, (list, tuple)) else [models]
    m0 = model_list[0]
    device = m0.embed.weight.device
    d_in = sum(int(m.c["hidden"]) for m in model_list)
    T = int(m0.c["seq_len"])
    S = max(1, T // 2)
    if ens_weights is None or len(ens_weights) != len(model_list):
        ens_weights = [1.0 / float(len(model_list)) for _ in model_list]
    else:
        s_w = sum(max(1e-6, float(w)) for w in ens_weights)
        ens_weights = [max(1e-6, float(w)) / s_w for w in ens_weights]

    canon_t, emit_t = tables(ctok, tagger.canon_lut)
    head_base = SessionPointer(d_in, canon_t, emit_t, d_proj=d_proj).to(device)
    if use_ddp and world > 1:
        for p in head_base.parameters():
            dist.broadcast(p.data, src=0)
    init_sd = {k: v.detach().clone() for k, v in head_base.state_dict().items()}

    ropes = [
        M.rope_tables(T, int(m.c.get("rope_dim", m.c["head_dim"] // 2)), m.c["rope_theta"], device)
        for m in model_list
    ]
    Wh0_list = [m.lm_head.weight.detach().float().contiguous() for m in model_list]
    et_raw = ctok.token_to_id("<|eot_id|>") if hasattr(ctok, "token_to_id") else None
    et = -1 if et_raw is None else int(et_raw)
    en_raw = ctok.token_to_id("<tool_call>") if hasattr(ctok, "token_to_id") else None
    ex_raw = ctok.token_to_id("</tool_call>") if hasattr(ctok, "token_to_id") else None
    en_id = -1 if en_raw is None else int(en_raw)
    ex_id = -1 if ex_raw is None else int(ex_raw)
    eos_id = int(getattr(ctok, "eos_id", m0.c.get("eos_id", M.EOS_ID)))

    n_docs = len(offs)
    if n_docs == 0:
        return None, {"status": "no_docs"}

    holdout_set = set(int(x) for x in holdout if 0 <= int(x) < n_docs)
    if oos_docs is not None:
        holdout_set |= set(int(x) for x in oos_docs if 0 <= int(x) < n_docs)
    if val_docs_override is not None:
        holdout_set |= set(int(x) for x in val_docs_override if 0 <= int(x) < n_docs)

    train_docs = np.asarray(sorted(set(range(n_docs)) - holdout_set), dtype=np.int64)
    if len(train_docs) == 0:
        train_docs = np.arange(n_docs, dtype=np.int64)

    if val_docs_override is not None and len(val_docs_override) > 0:
        val_pool = sorted(set(int(x) for x in val_docs_override if 0 <= int(x) < n_docs))
    else:
        val_pool = sorted(holdout_set) if holdout_set else list(range(min(8, n_docs)))
    if smoke_mode:
        val_pool = val_pool[: max(1, min(4, len(val_pool)))]

    oos_pool = (
        sorted(set(int(x) for x in oos_docs if 0 <= int(x) < n_docs))
        if (oos_docs is not None and len(oos_docs) > 0)
        else []
    )

    rng = np.random.default_rng((int(seed), 4321, int(rank)))

    @torch.no_grad()
    def _extract_cached_pool(doc_list, max_wins: int, two_per_doc: bool = True):
        out_cache = []
        for doc in doc_list:
            if len(out_cache) >= max_wins:
                break
            slo, shi = int(offs[doc, 0]), int(offs[doc, 1])
            has_eos = (shi > slo) and (int(toks[shi - 1]) == eos_id)
            shi_ne = shi - int(has_eos)
            n = shi_ne - slo
            if n < 4:
                continue
            doc_cats = np.asarray(cats[slo:shi_ne], dtype=np.uint8)
            arg_pos = np.flatnonzero((doc_cats[1:] == 6) | (doc_cats[1:] == 7)) + 1
            if len(arg_pos) == 0:
                continue
            w0 = 0 if int(arg_pos[0]) < T else max(0, min(n - T, int(arg_pos[0]) - T // 2))
            win_starts = [w0]
            if two_per_doc and n > T and len(arg_pos) > 4:
                anc = int(arg_pos[(len(arg_pos) * 3) // 4])
                w1 = max(0, min(n - T, anc - (3 * T) // 4))
                if abs(w1 - w0) < max(1, T // 4):
                    w1 = max(0, n - T)
                if w1 != w0:
                    win_starts.append(w1)
            for w_lo in win_starts:
                if len(out_cache) >= max_wins:
                    break
                w_hi = min(n, w_lo + T)
                ids_np = np.asarray(toks[slo + w_lo : slo + w_hi], dtype=np.int64)
                tags_np = doc_cats[w_lo + 1 : w_hi]
                qi = np.flatnonzero((tags_np == 6) | (tags_np == 7))
                if len(qi) == 0:
                    continue
                ids = torch.from_numpy(ids_np).to(device)
                m_states = [_eval_member_window(m, r, ids, eos_id, et) for m, r in zip(model_list, ropes)]
                h_ptr = concat_pointer_views([ms[0] for ms in m_states]).detach()
                out_cache.append((ids, qi, h_ptr, m_states))
        return out_cache

    # Sort `oos_pool` longest-first across ranks (`KNOWN_FAILURES.md` #2)
    oos_sorted = sorted(oos_pool, key=lambda d: -(int(offs[d, 1]) - int(offs[d, 0])))
    local_oos = oos_sorted[rank::world] if (use_ddp and world > 1 and len(oos_sorted) >= world) else oos_sorted
    max_oos_wins = 3 if smoke_mode else (14 if device.type == "cuda" else 4)
    oos_cache = _extract_cached_pool(local_oos, max_wins=max_oos_wins, two_per_doc=True) if local_oos else []

    max_tr_wins = 3 if smoke_mode else (10 if device.type == "cuda" else 4)
    tr_sample_n = min(len(train_docs), max_tr_wins * 2)
    tr_chosen = [int(x) for x in rng.choice(train_docs, size=max(1, tr_sample_n), replace=False)]
    tr_cache = _extract_cached_pool(tr_chosen, max_wins=max_tr_wins, two_per_doc=False)
    if not tr_cache:
        slo, shi = int(offs[0, 0]), min(int(offs[0, 1]), int(offs[0, 0]) + T)
        ids = torch.from_numpy(np.asarray(toks[slo:shi], dtype=np.int64)).to(device)
        with torch.no_grad():
            ms0 = [_eval_member_window(m, r, ids, eos_id, et) for m, r in zip(model_list, ropes)]
            hp0 = concat_pointer_views([ms[0] for ms in ms0]).detach()
        tr_cache = [(ids, np.arange(max(1, len(ids) - 1), dtype=np.int64), hp0, ms0)]

    q_batch_cfg = 48 if smoke_mode else (160 if device.type == "cuda" else 48)

    def _run_cached_steps(head: SessionPointer, cache_pool, n_steps: int, lr_hi: float, lr_lo: float, wd: float, grad_clip: float = 2.0):
        if n_steps <= 0 or not cache_pool:
            return
        trainable = [p for p in head.parameters() if p.requires_grad]
        if not trainable:
            return
        optim = torch.optim.AdamW(trainable, lr=lr_hi, weight_decay=wd, fused=(device.type == "cuda"))
        head.train()
        for it in range(n_steps):
            prog = float(it) / float(max(1, n_steps - 1))
            optim.param_groups[0]["lr"] = lr_lo + 0.5 * (lr_hi - lr_lo) * (1.0 + math.cos(math.pi * prog))
            w_idx = int(rng.integers(len(cache_pool)))
            ids, qi, h_ptr, m_states = cache_pool[w_idx]
            qb = min(q_batch_cfg, max(8, len(qi))) if smoke_mode else q_batch_cfg
            ix_np = rng.choice(qi, size=qb, replace=(len(qi) < qb))
            ix = torch.as_tensor(ix_np, dtype=torch.long, device=device)
            with torch.no_grad():
                lm = _eval_ensemble_query_logp(m_states, Wh0_list, ens_weights, ix)
            tgt = ids.index_select(0, ix + 1)
            state = head.prepare(ids, h_ptr, eos_id=eos_id)
            nll, _ = head(ids, h_ptr, ix, lm, state, target=tgt)
            optim.zero_grad(set_to_none=True)
            nll.mean().backward()
            if use_ddp and world > 1:
                _sync_trainable_grads(head, world)
            torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
            optim.step()
        head.eval()

    # Arm 1 (`warm_oos`): Phase-1 warmstart on `train_docs` + Phase-2 OOS fine-tune & gate calibration
    head_warm = copy.deepcopy(head_base)
    head_warm.load_state_dict(init_sd)
    head_warm.set_oos_calibration_mode(False)
    _run_cached_steps(head_warm, tr_cache, 4 if smoke_mode else 90, 2.2e-3, 6.0e-4, wd=0.006)
    if oos_cache:
        _run_cached_steps(head_warm, oos_cache, 2 if smoke_mode else 50, 9.0e-4, 3.0e-4, wd=0.008)
        head_warm.set_oos_calibration_mode(True)
        _run_cached_steps(head_warm, oos_cache, 2 if smoke_mode else 36, 8.0e-4, 2.0e-4, wd=0.003, grad_clip=1.5)
        head_warm.set_oos_calibration_mode(False)
    sd_warm = {k: v.detach().clone() for k, v in head_warm.state_dict().items()}

    # Arm 2 (`pure_oos`): Trained 100% from scratch strictly on unseen singleton-repo `oos_cache` (`sr-30` style)
    head_pure = head_base
    head_pure.load_state_dict(init_sd)
    head_pure.set_oos_calibration_mode(False)
    if oos_cache:
        _run_cached_steps(head_pure, oos_cache, 5 if smoke_mode else 160, 2.5e-3, 2.5e-4, wd=0.008)
    else:
        head_pure.load_state_dict(sd_warm)
    sd_pure = {k: v.detach().clone() for k, v in head_pure.state_dict().items()}

    del tr_cache, oos_cache

    # Exact all-argument-token `<tool_call>`-gated sliding-window evaluation on disjoint `val_pool`
    # Pre-enumerate windows across `val_pool` and sort longest-first (`KNOWN_FAILURES.draft.md` #2)
    all_val_wins = []
    for doc in val_pool:
        slo, shi = int(offs[doc, 0]), int(offs[doc, 1])
        has_eos = (shi > slo) and (int(toks[shi - 1]) == eos_id)
        shi_ne = shi - int(has_eos)
        n = shi_ne - slo
        if n < 2:
            continue
        lo, prev_hi = 0, 0
        while True:
            hi = min(n, lo + T)
            score_from = max(1, prev_hi - lo)
            cats_sl = np.asarray(cats[slo + lo + score_from : slo + hi], dtype=np.uint8)
            if np.any((cats_sl == 6) | (cats_sl == 7)):
                all_val_wins.append((hi - lo, int(doc), slo + lo, slo + hi, score_from))
                if smoke_mode and len(all_val_wins) >= max(2, world * 2):
                    break
            if hi >= n:
                break
            prev_hi = hi
            lo += S
        if smoke_mode and len(all_val_wins) >= max(2, world * 2):
            break

    all_val_wins.sort(key=lambda w: (-w[0], w[1], w[2]))
    local_wins = all_val_wins[rank::world] if (use_ddp and world > 1) else all_val_wins

    head_warm.eval()
    head_pure.eval()
    pb_lens = ctok.pb_lens
    # [nll_warm, nll_pure, nll_base, tok_cnt, byte_cnt]
    stats = torch.zeros(5, dtype=torch.float64, device=device)

    with torch.no_grad():
        for _, _, w_lo, w_hi, score_from in local_wins:
            ids_np = np.asarray(toks[w_lo:w_hi], dtype=np.int64)
            cats_np = np.asarray(cats[w_lo:w_hi], dtype=np.uint8)
            arg_mask = (cats_np[score_from:] == 6) | (cats_np[score_from:] == 7)
            if not np.any(arg_mask):
                continue
            q_pos_np = np.flatnonzero(arg_mask) + (score_from - 1)
            if smoke_mode and len(q_pos_np) > 128:
                q_pos_np = q_pos_np[:128]
            ids = torch.from_numpy(ids_np).to(device)
            m_states = [_eval_member_window(m, r, ids, eos_id, et) for m, r in zip(model_list, ropes)]
            h_ptr = concat_pointer_views([ms[0] for ms in m_states]).detach()

            st_warm = head_warm.prepare(ids, h_ptr, eos_id=eos_id)
            st_pure = head_pure.prepare(ids, h_ptr, eos_id=eos_id)

            if en_id >= 0:
                tc_ix = call_positions(ids, en_id, ex_id, et, eos=eos_id)
                tc_set = set(tc_ix.cpu().tolist())
                in_tc = torch.tensor([int(p_i) in tc_set for p_i in q_pos_np], dtype=torch.bool, device=device)
            else:
                in_tc = torch.ones(len(q_pos_np), dtype=torch.bool, device=device)

            q_ix = torch.from_numpy(q_pos_np).to(device=device, dtype=torch.long)
            tgt = ids.index_select(0, q_ix + 1)

            w_nll_sum = 0.0
            p_nll_sum = 0.0
            b_nll_sum = 0.0
            for c0 in range(0, len(q_ix), 128):
                qc = q_ix[c0 : c0 + 128]
                tc = tgt[c0 : c0 + 128]
                mc = in_tc[c0 : c0 + 128]
                lm_c = _eval_ensemble_query_logp(m_states, Wh0_list, ens_weights, qc)
                nll_w, base_c = head_warm(ids, h_ptr, qc, lm_c, st_warm, target=tc)
                nll_p, _ = head_pure(ids, h_ptr, qc, lm_c, st_pure, target=tc)
                w_nll_sum += float(torch.where(mc, nll_w, base_c).sum().item())
                p_nll_sum += float(torch.where(mc, nll_p, base_c).sum().item())
                b_nll_sum += float(base_c.sum().item())

            tgt_bytes = float(pb_lens[ids_np[q_pos_np + 1]].sum())
            stats += torch.tensor(
                [w_nll_sum, p_nll_sum, b_nll_sum, float(len(q_pos_np)), tgt_bytes],
                dtype=torch.float64,
                device=device,
            )
            if smoke_mode and float(stats[3].item()) >= 64.0:
                break

    if use_ddp and world > 1:
        dist.all_reduce(stats)

    tot_w, tot_p, tot_b, tot_toks, tot_bytes = [float(x) for x in stats.tolist()]
    denom_bits = max(1.0, tot_bytes) * math.log(2.0)
    bpb_warm = tot_w / denom_bits
    bpb_pure = tot_p / denom_bits
    base_bpb = tot_b / denom_bits

    use_pure = bpb_pure <= bpb_warm
    ptr_bpb = bpb_pure if use_pure else bpb_warm
    chosen_sd = sd_pure if use_pure else sd_warm
    head_pure.load_state_dict(chosen_sd)
    gain_bpb = base_bpb - ptr_bpb
    keep_ptr = (not smoke_mode and gain_bpb > 5e-5) or (smoke_mode and gain_bpb > -0.10)

    info = {
        "enabled": bool(keep_ptr),
        "chosen_arm": "pure_oos" if use_pure else "warm_oos",
        "d_in": int(d_in),
        "d_proj": int(d_proj),
        "n_experts": int(head_pure.n_experts),
        "val_base_bpb": round(base_bpb, 6),
        "val_warm_oos_bpb": round(bpb_warm, 6),
        "val_pure_oos_bpb": round(bpb_pure, 6),
        "val_pointer_bpb": round(ptr_bpb, 6),
        "val_gain_bpb": round(gain_bpb, 6),
        "val_tokens": int(round(tot_toks)),
        "val_bytes": int(round(tot_bytes)),
        "wall_s": round(time.perf_counter() - t0, 2),
    }

    if rank == 0:
        print(f"[pointer] {info}", flush=True)
        os.makedirs(out, exist_ok=True)
        ptr_path = os.path.join(out, "pointer.pt")
        if keep_ptr:
            torch.save(
                {
                    "d_in": int(d_in),
                    "d_proj": int(d_proj),
                    "canon": head_pure.canon.detach().cpu(),
                    "emissions": head_pure.emissions.detach().cpu(),
                    "state_dict": {k: v.detach().cpu() for k, v in head_pure.state_dict().items()},
                },
                ptr_path,
            )
        elif os.path.exists(ptr_path):
            os.remove(ptr_path)

    if not keep_ptr:
        return None, info
    return head_pure.eval(), info
