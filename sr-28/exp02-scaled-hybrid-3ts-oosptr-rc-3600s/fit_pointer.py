"""8-GPU Sharded HBM-Resident OOS Calibration for `MultiScaleSessionPointer` (`exp02`).

Eliminates Stage-A in-sample gate collapse (`sr-42/exp04` `-0.00216` BPB vs pure OOS `-0.00404`
to `-0.00540` BPB in `sr-40/exp03` & `sr-30/exp01`):
  1. Pre-extracts `[RMSNorm(h_final), RMSNorm(h_mid)]` AND `dyn_cfg`-conditioned base LM
     target log-probs / uncertainty features on unseen-repo `oos_fit_texts` (`96` docs) and
     strictly repo-disjoint `val_holdout_texts` (`24` docs), sharded longest-first across all 8 GPUs.
  2. Fits `MultiScaleSessionPointer` purely in HBM across all 8 GPUs in lockstep (`dist.all_reduce`
     on a single flat gradient buffer per step) with 90% `tool_args` + 10% `tool_call` shell
     supervision, AdamW (`weight_decay=0.02`), and cosine LR decay.
  3. Selects the best checkpoint by exact `nanotb.score`-aligned `tool_args` BPB on disjoint
     `val_holdout_texts` and verifies multi-doc `<eos>` causality (`<= 1e-5`) before enabling.
"""

from __future__ import annotations

import copy
import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from nanotb.score import assistant_spans, model_output_mask, span_bytes, tool_args_spans, tool_call_spans

import model as M
from pointer import (
    MultiScaleSessionPointer,
    build_pointer_lexical_tables,
    compute_session_hashes,
)


def _build_ptr_window_specs(
    w_helper: M._M,
    texts: Sequence[str],
    seq_len: int,
    min_doc_toks: int,
    rank: int,
    world: int,
    smoke_mode: bool = False,
) -> Tuple[np.ndarray, List[Tuple[int, int, List[int], np.ndarray, np.ndarray]], int]:
    """Build longest-first sharded `(d_idx, sf, win_ids_list, ta_sel_np, tc_sel_np)` specs."""
    n_docs = len(texts)
    doc_bytes_np = np.zeros(n_docs, dtype=np.float64)
    all_specs = []
    S = max(1, seq_len // 2)
    max_wins = 2 if smoke_mode else 8

    for d_idx, text in enumerate(texts):
        if not text:
            continue
        ids_list = w_helper.tokenize(text)
        if len(ids_list) <= min_doc_toks:
            continue
        offs_list = w_helper.token_offsets(text)
        asst_sp = assistant_spans(text)
        tc_sp = tool_call_spans(text, asst_sp)
        a_spans = tool_args_spans(text, tc_sp)
        if not a_spans or not offs_list:
            continue
        offs_np = np.asarray(offs_list, dtype=np.int64)
        a_mask = model_output_mask(text, offs_np, a_spans)
        tc_mask = model_output_mask(text, offs_np, tc_sp) & (~a_mask)

        lo, prev, w_cnt, last_hi = 0, 0, 0, 0
        n_tok = len(ids_list)
        doc_wins = []
        while lo < n_tok and w_cnt < max_wins:
            hi = min(lo + seq_len, n_tok)
            sf = max(1, prev - lo)
            win_ids = ids_list[lo:hi]
            ta_sub = a_mask[lo:hi]
            tc_sub = tc_mask[lo:hi]
            if len(win_ids) > sf and bool(ta_sub[sf:].any()):
                doc_wins.append(
                    (
                        len(win_ids),
                        d_idx,
                        lo,
                        sf,
                        win_ids,
                        ta_sub[sf : len(win_ids)].copy(),
                        tc_sub[sf : len(win_ids)].copy(),
                    )
                )
                last_hi = hi
                w_cnt += 1
            elif not smoke_mode:
                last_hi = hi
                w_cnt += 1
            if hi == n_tok:
                break
            prev = hi
            lo += S

        if not doc_wins:
            continue
        if smoke_mode:
            eval_spans = []
            for (_, _, w_lo_i, sf_i, win_ids_i, _, _) in doc_wins:
                c0 = int(offs_np[w_lo_i + sf_i, 0])
                c1 = int(offs_np[w_lo_i + len(win_ids_i) - 1, 1])
                for (a, b) in a_spans:
                    if b > c0 and a < c1:
                        eval_spans.append((max(a, c0), min(b, c1)))
            a_bytes = span_bytes(text, eval_spans)
        elif last_hi < n_tok:
            char_hi = int(offs_np[last_hi - 1, 1])
            clipped_spans = [(a, min(b, char_hi)) for (a, b) in a_spans if a < char_hi]
            a_bytes = span_bytes(text, clipped_spans)
        else:
            a_bytes = span_bytes(text, a_spans)
        if a_bytes <= 0:
            continue
        doc_bytes_np[d_idx] = float(a_bytes)
        all_specs.extend(doc_wins)

    all_specs.sort(key=lambda x: (-x[0], x[1], x[2]))
    my_specs = [
        (d_idx, sf, win_ids, ta_sel, tc_sel)
        for (_, d_idx, _, sf, win_ids, ta_sel, tc_sel) in all_specs[rank::world]
    ]
    return doc_bytes_np, my_specs, len(all_specs)


@torch.no_grad()
def _extract_ptr_windows_hbm(
    model,
    pointer: MultiScaleSessionPointer,
    w_helper: M._M,
    win_specs: List[Tuple[int, int, List[int], np.ndarray, np.ndarray]],
    dyn_cfg: dict,
    head_fisher: torch.Tensor,
    seq_len: int,
    device: torch.device,
) -> List[Dict[str, torch.Tensor]]:
    """Pre-extract dual-depth `x_in` + `dyn_cfg` base target log-probs / uncertainty scalars in HBM."""
    if not win_specs:
        return []
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = M.rope_tables(seq_len, r_dim, model.c["rope_theta"], device)
    eos_id = int(model.c["eos_id"])
    eot_id_h = int(w_helper.eot_id)
    Wh0 = model.lm_head.weight.detach().float()
    V = int(Wh0.shape[0])
    inv_log_v = 1.0 / math.log(float(V))
    store_dt = torch.bfloat16 if device.type == "cuda" else torch.float32

    extracted: List[Dict[str, torch.Tensor]] = []
    for (_d_idx, sf, win_ids_list, ta_sel_np, tc_sel_np) in win_specs:
        T_w = len(win_ids_list)
        if T_w <= sf:
            continue
        ids_2d = torch.tensor([win_ids_list], dtype=torch.long, device=device)
        cu_r, _, pos_r, dk_r = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
        cos_r = rope_cos.index_select(0, pos_r)
        sin_r = rope_sin.index_select(0, pos_r)
        ids_1d = ids_2d.reshape(-1)
        log_pos_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
        sink_r = (~dk_r) | (ids_1d == eot_id_h) if eot_id_h >= 0 else (~dk_r)

        hf, hm = model.hidden(
            ids_1d,
            cos_r,
            sin_r,
            dk_r,
            cu_r,
            max(1, T_w),
            log_pos=log_pos_r,
            sink_local=sink_r,
            return_mid=True,
        )
        x_in = pointer.encode_dual_hidden(hf, hm).to(store_dt)

        w_np, reset_np = M.compute_causal_role_and_reset(win_ids_list, w_helper._role_tbl)
        w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
        base_logits = M.dyn_logits_from_h_static(
            Wh0,
            hf,
            ids_1d,
            w_tgt,
            w_np,
            reset_np,
            head_fisher,
            dyn_cfg,
            bij_lut=w_helper._bij_lut,
        )

        # Query positions `q` in `[sf - 1, T_w - 1)` predict target `ids_1d[q + 1]` in `[sf, T_w)`
        q_base_off = sf - 1
        ta_rel = np.flatnonzero(ta_sel_np)
        tc_rel = np.flatnonzero(tc_sel_np)
        if len(ta_rel) == 0:
            continue

        q_ta = torch.from_numpy(ta_rel + q_base_off).to(device=device, dtype=torch.int64)
        q_tc = torch.from_numpy(tc_rel + q_base_off).to(device=device, dtype=torch.int64)
        q_union = torch.unique(torch.cat([q_ta, q_tc], dim=0), sorted=True) if q_tc.numel() > 0 else q_ta

        logits_q = base_logits.index_select(0, q_union).float()
        logp_q = F.log_softmax(logits_q, dim=-1)
        prob_q = logp_q.exp()
        targets_q = ids_1d.index_select(0, q_union + 1)
        base_logp_y = logp_q.gather(1, targets_q[:, None]).squeeze(1)

        lm_ent = -(prob_q * logp_q).sum(dim=-1, keepdim=True) * inv_log_v
        top2_vals, top2_idx = torch.topk(prob_q, k=2, dim=-1)
        lm_feats = torch.cat(
            [lm_ent, top2_vals[:, 0:1], top2_vals[:, 0:1] - top2_vals[:, 1:2]],
            dim=-1,
        )
        lm_top1_id = top2_idx[:, 0]

        is_ta_in_union = torch.isin(q_union, q_ta)
        all_hashes, doc_id = compute_session_hashes(
            ids_1d, pointer.canon_lut, eos_id, pointer.canon_orders, pointer.exact_orders
        )

        del base_logits, logits_q, logp_q, prob_q, hf, hm
        extracted.append(
            {
                "x_in": x_in,
                "ids": ids_1d,
                "all_hashes": all_hashes,
                "doc_id": doc_id,
                "q_union": q_union,
                "is_ta": is_ta_in_union,
                "base_logp_y": base_logp_y,
                "lm_feats": lm_feats,
                "lm_top1_id": lm_top1_id,
            }
        )
    return extracted


@torch.no_grad()
def _eval_ptr_val_bpb(
    pointer: MultiScaleSessionPointer,
    val_windows: List[Dict[str, torch.Tensor]],
    total_val_bytes: float,
    device: torch.device,
    use_ddp: bool,
) -> Tuple[float, float]:
    """Return `(base_val_bpb, mixed_val_bpb)` across all ranks on exact `tool_args` targets."""
    stats = torch.zeros(2, dtype=torch.float64, device=device)
    pointer.eval()
    for w in val_windows:
        ta_mask = w["is_ta"]
        if not bool(ta_mask.any()):
            continue
        q_ta = w["q_union"][ta_mask]
        lp_base = w["base_logp_y"][ta_mask]
        lm_f = w["lm_feats"][ta_mask]
        lm_id = w["lm_top1_id"][ta_mask]
        lp_mix = pointer.forward_train_positions(
            x_in=w["x_in"],
            ids=w["ids"],
            q_pos=q_ta,
            base_logp_y=lp_base,
            lm_feats=lm_f,
            lm_top1_id=lm_id,
            all_hashes=w["all_hashes"],
            doc_id=w["doc_id"],
        )
        stats[0] += -lp_base.double().sum()
        stats[1] += -lp_mix.double().sum()

    if use_ddp:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    denom = max(1.0, float(total_val_bytes)) * math.log(2.0)
    return float(stats[0].item()) / denom, float(stats[1].item()) / denom


@torch.no_grad()
def verify_pointer_causality_and_isolation(
    pointer: MultiScaleSessionPointer,
    device: torch.device,
) -> Tuple[float, float]:
    """Verify prefix causality (`causal_check`) AND `<eos>` session isolation (`stateless_probe`)."""
    pointer.eval()
    D = pointer.d_model
    V = pointer.vocab_size
    eos_id = pointer.eos_id
    g = torch.Generator(device="cpu")
    g.manual_seed(20261201)

    # 1. Causality: mutate suffix `ids[T//2:]` and hidden states `hf[T//2:], hm[T//2:]`, verify `out[:T//2]` == 0 diff
    T = 160
    ids_a = torch.randint(4, min(V, 512), (T,), generator=g, dtype=torch.int64)
    ids_a[52] = eos_id
    ids_a[108] = eos_id
    hf_a = torch.randn((T, D), generator=g, dtype=torch.float32)
    hm_a = torch.randn((T, D), generator=g, dtype=torch.float32)
    logits_a = torch.randn((T, V), generator=g, dtype=torch.float32)

    split = 84
    ids_b = ids_a.clone()
    ids_b[split:] = torch.randint(4, min(V, 512), (T - split,), generator=g, dtype=torch.int64)
    hf_b = hf_a.clone()
    hf_b[split:] = torch.randn((T - split, D), generator=g, dtype=torch.float32)
    hm_b = hm_a.clone()
    hm_b[split:] = torch.randn((T - split, D), generator=g, dtype=torch.float32)
    logits_b = logits_a.clone()
    logits_b[split:] = torch.randn((T - split, V), generator=g, dtype=torch.float32)

    out_a = pointer.forward_1d(logits_a.to(device), ids_a.to(device), hf_a.to(device), hm_a.to(device))
    out_b = pointer.forward_1d(logits_b.to(device), ids_b.to(device), hf_b.to(device), hm_b.to(device))
    cau_diff = float((out_a[:split] - out_b[:split]).abs().max().item())

    # 2. `<eos>` isolation: prepending `doc0 + <eos>` before `doc1` must produce identical outputs on `doc1`!
    T1 = 64
    doc1_ids = ids_a[109 : 109 + min(T1, T - 109)].clone()
    doc1_hf = hf_a[109 : 109 + len(doc1_ids)].clone()
    doc1_hm = hm_a[109 : 109 + len(doc1_ids)].clone()
    doc1_logits = logits_a[109 : 109 + len(doc1_ids)].clone()

    packed_ids = torch.cat([ids_a[:53], doc1_ids], dim=0)  # `ids_a[52] == eos_id`
    packed_hf = torch.cat([hf_a[:53], doc1_hf], dim=0)
    packed_hm = torch.cat([hm_a[:53], doc1_hm], dim=0)
    packed_logits = torch.cat([logits_a[:53], doc1_logits], dim=0)

    out_solo = pointer.forward_1d(doc1_logits.to(device), doc1_ids.to(device), doc1_hf.to(device), doc1_hm.to(device))
    out_pack = pointer.forward_1d(packed_logits.to(device), packed_ids.to(device), packed_hf.to(device), packed_hm.to(device))
    iso_diff = float((out_solo - out_pack[53:]).abs().max().item())
    return cau_diff, iso_diff


def fit_session_pointer(
    model,
    ctok: M.CopyTikTok,
    vocab_bytes: Sequence[bytes],
    dyn_cfg: dict,
    head_fisher: torch.Tensor,
    fit_texts: Sequence[str],
    val_texts: Sequence[str],
    seq_len: int,
    device: torch.device,
    rank: int = 0,
    world: int = 1,
    use_ddp: bool = False,
    n_steps: int = 280,
    wins_per_rank_step: int = 2,
    max_fit_s: float = 40.0,
    lr: float = 2.5e-3,
    weight_decay: float = 0.05,
    eval_every: int = 35,
    min_gain_bpb: float = 0.00015,
    d_head: int = 64,
    seed: int = 1337,
    smoke_mode: bool = False,
) -> Tuple[Optional[MultiScaleSessionPointer], dict]:
    """Fit `MultiScaleSessionPointer` on unseen-repo `fit_texts` and gate on `val_texts`."""
    t0 = time.perf_counter()
    eos_id = int(model.c["eos_id"])
    d_model = int(model.c["hidden"])
    vocab_size = int(model.c["vocab"])

    if len(fit_texts) == 0 or len(val_texts) == 0:
        return None, {"status": "no_holdout_texts", "kept": False, "fit_s": 0.0}

    lex_tables = build_pointer_lexical_tables(vocab_bytes, eos_id=eos_id)
    torch.manual_seed(int(seed) + 77777)
    pointer = MultiScaleSessionPointer(
        d_model=d_model,
        vocab_size=vocab_size,
        eos_id=eos_id,
        canon_lut=lex_tables["canon_lut"],
        emit_luts=lex_tables["emit_luts"],
        use_mid=True,
        n_heads=2,
        d_head=int(d_head),
        d_gate=96,
        q_chunk=256 if not smoke_mode else 128,
        max_gate=0.95,
    ).to(device=device, dtype=torch.float32)

    if use_ddp:
        for p in pointer.parameters():
            dist.broadcast(p.data, src=0)

    w_helper = M._M(model, ctok, device, seq_len, dyn_cfg=dyn_cfg, head_fisher=head_fisher)
    min_doc_toks = 32 if smoke_mode else 128

    fit_bytes_np, my_fit_specs, n_fit_wins = _build_ptr_window_specs(
        w_helper, fit_texts, seq_len, min_doc_toks, rank, world, smoke_mode=smoke_mode
    )
    val_bytes_np, my_val_specs, n_val_wins = _build_ptr_window_specs(
        w_helper, val_texts, seq_len, min_doc_toks, rank, world, smoke_mode=smoke_mode
    )
    total_fit_bytes = float(fit_bytes_np[fit_bytes_np > 0].sum())
    total_val_bytes = float(val_bytes_np[val_bytes_np > 0].sum())

    if n_fit_wins == 0 or n_val_wins == 0 or total_val_bytes <= 0:
        return None, {
            "status": "insufficient_windows",
            "kept": False,
            "n_fit_wins": int(n_fit_wins),
            "n_val_wins": int(n_val_wins),
            "fit_s": round(time.perf_counter() - t0, 2),
        }

    t_ext0 = time.perf_counter()
    fit_windows = _extract_ptr_windows_hbm(
        model, pointer, w_helper, my_fit_specs, dyn_cfg, head_fisher, seq_len, device
    )
    val_windows = _extract_ptr_windows_hbm(
        model, pointer, w_helper, my_val_specs, dyn_cfg, head_fisher, seq_len, device
    )
    ext_s = time.perf_counter() - t_ext0

    base_val_bpb, init_mix_bpb = _eval_ptr_val_bpb(
        pointer, val_windows, total_val_bytes, device, use_ddp
    )
    best_val_bpb = base_val_bpb
    best_step = 0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    if init_mix_bpb < best_val_bpb:
        best_val_bpb = init_mix_bpb
        best_state = {k: v.detach().clone() for k, v in pointer.state_dict().items()}

    eff_steps = 8 if smoke_mode else int(n_steps)
    eff_eval_every = 4 if smoke_mode else max(10, int(eval_every))
    params = [p for p in pointer.parameters() if p.requires_grad]
    total_param_numel = sum(p.numel() for p in params)
    flat_buf = torch.zeros(total_param_numel + 2, dtype=torch.float32, device=device)

    decay_params = [p for n, p in pointer.named_parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_params = [p for n, p in pointer.named_parameters() if p.requires_grad and p.ndim < 2]
    opt = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": float(weight_decay)},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=float(lr),
        betas=(0.9, 0.98),
        eps=1e-8,
    )

    rng = np.random.default_rng(int(seed) + 91000 + rank * 997)
    n_local = len(fit_windows)
    steps_run = 0
    stop_t = torch.zeros(1, dtype=torch.int32, device=device)

    for step in range(1, eff_steps + 1):
        # Cosine LR with 8% warmup
        warmup_steps = max(2, int(0.08 * eff_steps))
        if step <= warmup_steps:
            cur_lr = float(lr) * (float(step) / float(warmup_steps))
        else:
            prog = float(step - warmup_steps) / float(max(1, eff_steps - warmup_steps))
            cur_lr = float(lr) * (0.06 + 0.94 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        pointer.train()
        opt.zero_grad(set_to_none=True)

        if n_local > 0:
            k_pick = min(int(wins_per_rank_step), n_local)
            idxs = rng.choice(n_local, size=k_pick, replace=False)
            loss_sum = torch.zeros((), dtype=torch.float32, device=device)
            tok_cnt = 0
            for wi in idxs:
                w = fit_windows[int(wi)]
                q_union = w["q_union"]
                is_ta = w["is_ta"]
                # Sample 100% of tool_args (up to 768/win) + ~12% of tc_shell so 90%+ weight is exact tool_args
                ta_idx = torch.nonzero(is_ta, as_tuple=False).squeeze(-1)
                tc_idx = torch.nonzero(~is_ta, as_tuple=False).squeeze(-1)
                if ta_idx.numel() > 768:
                    perm_ta = rng.choice(int(ta_idx.numel()), size=768, replace=False)
                    perm_ta.sort()
                    ta_idx = ta_idx[torch.from_numpy(perm_ta).to(device=device, dtype=torch.int64)]
                if tc_idx.numel() > 0:
                    n_tc_keep = min(int(tc_idx.numel()), max(1, int(round(0.11 * float(ta_idx.numel())))))
                    perm_tc = rng.choice(int(tc_idx.numel()), size=n_tc_keep, replace=False)
                    perm_tc.sort()
                    sel_u = torch.sort(torch.cat([ta_idx, tc_idx[torch.from_numpy(perm_tc).to(device=device, dtype=torch.int64)]], dim=0)).values
                else:
                    sel_u = ta_idx

                if sel_u.numel() == 0:
                    continue
                lp_mix = pointer.forward_train_positions(
                    x_in=w["x_in"],
                    ids=w["ids"],
                    q_pos=q_union[sel_u],
                    base_logp_y=w["base_logp_y"][sel_u],
                    lm_feats=w["lm_feats"][sel_u],
                    lm_top1_id=w["lm_top1_id"][sel_u],
                    all_hashes=w["all_hashes"],
                    doc_id=w["doc_id"],
                )
                loss_sum = loss_sum - lp_mix.sum()
                tok_cnt += int(sel_u.numel())

            if tok_cnt > 0:
                loss_sum.backward()
            else:
                (sum(p.sum() for p in params) * 0.0).backward()
            local_nll = float(loss_sum.detach().item())
            local_cnt = float(tok_cnt)
        else:
            (sum(p.sum() for p in params) * 0.0).backward()
            local_nll = 0.0
            local_cnt = 0.0

        # Pack all gradients + [local_nll, local_cnt] into ONE flat buffer for single-collective DDP sync
        off = 0
        for p in params:
            n_p = p.numel()
            if p.grad is not None:
                flat_buf[off : off + n_p].copy_(p.grad.reshape(-1))
            else:
                flat_buf[off : off + n_p].zero_()
            off += n_p
        flat_buf[total_param_numel] = local_nll
        flat_buf[total_param_numel + 1] = local_cnt

        if use_ddp:
            dist.all_reduce(flat_buf, op=dist.ReduceOp.SUM)

        glob_cnt = max(1.0, float(flat_buf[total_param_numel + 1].item()))
        inv_cnt = 1.0 / glob_cnt
        off = 0
        for p in params:
            n_p = p.numel()
            p.grad = (flat_buf[off : off + n_p] * inv_cnt).view_as(p).clone()
            off += n_p

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        steps_run = step

        if (step % eff_eval_every == 0) or (step == eff_steps):
            _, cur_val_bpb = _eval_ptr_val_bpb(
                pointer, val_windows, total_val_bytes, device, use_ddp
            )
            if math.isfinite(cur_val_bpb) and cur_val_bpb < best_val_bpb:
                best_val_bpb = cur_val_bpb
                best_step = step
                best_state = {k: v.detach().clone() for k, v in pointer.state_dict().items()}

            # Broadcast rank-0 wall-clock check at eval boundaries so all ranks stop at the exact same step
            if step < eff_steps:
                if rank == 0 and (time.perf_counter() - t0) >= float(max_fit_s):
                    stop_t.fill_(1)
                if use_ddp:
                    dist.broadcast(stop_t, src=0)
                if int(stop_t.item()) != 0:
                    break

    del fit_windows, val_windows
    if device.type == "cuda":
        torch.cuda.empty_cache()

    val_gain = base_val_bpb - best_val_bpb
    eff_min_gain = -1.0 if smoke_mode else float(min_gain_bpb)

    if best_state is not None:
        pointer.load_state_dict(best_state)
    pointer.eval()
    pointer.q_chunk = 512 if not smoke_mode else 128

    cau_diff, iso_diff = verify_pointer_causality_and_isolation(pointer, device)
    cau_ok = math.isfinite(cau_diff) and cau_diff <= 1e-5 and math.isfinite(iso_diff) and iso_diff <= 1e-5

    keep_ptr = bool(
        cau_ok
        and (best_state is not None or smoke_mode)
        and math.isfinite(val_gain)
        and val_gain >= eff_min_gain
    )

    info = {
        "status": "enabled" if keep_ptr else ("rejected_causality" if not cau_ok else "rejected_below_min_gain"),
        "kept": keep_ptr,
        "fit_docs": int(len(fit_texts)),
        "val_docs": int(len(val_texts)),
        "n_fit_wins": int(n_fit_wins),
        "n_val_wins": int(n_val_wins),
        "fit_bytes": int(round(total_fit_bytes)),
        "val_bytes": int(round(total_val_bytes)),
        "steps_run": int(steps_run),
        "best_step": int(best_step),
        "val_base_bpb": round(base_val_bpb, 6),
        "val_best_bpb": round(best_val_bpb, 6),
        "val_gain_bpb": round(val_gain, 6),
        "causal_max_diff": float(cau_diff),
        "eos_iso_diff": float(iso_diff),
        "extract_s": round(ext_s, 2),
        "fit_s": round(time.perf_counter() - t0, 2),
    }
    if rank == 0:
        print(f"[pointer holdout] {info}", flush=True)

    return (pointer if keep_ptr else None), info
