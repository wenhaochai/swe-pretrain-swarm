"""Distributed Pointer fitting (V1 + V2) and paired unseen-repo holdout ablation + calibration.

Runs post-training inside train.py using ONLY /data/train trajectories (training docs for fitting,
unseen-repo holdout docs held out before training for ablation and selection). Never touches /data/dev.
"""
import math
import time
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import model as M
import pointer_v2 as PV2
import turn_ttt as TT


def _is_dist():
    return dist.is_available() and dist.is_initialized()


def _dist_info():
    if _is_dist():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


def _allreduce_sum_f64(vals, device):
    t = torch.tensor(vals, dtype=torch.float64, device=device)
    if _is_dist():
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t.tolist()


def _shard_balanced(docs, rank: int, world: int, max_len: int = 32768):
    """Longest-processing-time greedy sharding across ranks so all ranks share equal token work."""
    if world <= 1 or len(docs) == 0:
        return list(docs)
    indexed = sorted(range(len(docs)), key=lambda i: min(len(docs[i]), max_len), reverse=True)
    loads = [0] * world
    buckets = [[] for _ in range(world)]
    for i in indexed:
        r_min = min(range(world), key=lambda r: loads[r])
        buckets[r_min].append(docs[i])
        loads[r_min] += min(len(docs[i]), max_len)
    return buckets[rank]


def _make_hyperball_swa_sd(swa_sd: dict, final_sd: dict) -> dict:
    """Re-project 2D matrices of SWA back onto the final checkpoint's Frobenius sphere ||W_final||_F."""
    out = {}
    for k, v in swa_sd.items():
        if k in final_sd and v.ndim == 2 and v.is_floating_point():
            wf = final_sd[k].float()
            ws = v.float()
            nf = float(torch.linalg.vector_norm(wf).item())
            ns = float(torch.linalg.vector_norm(ws).item())
            if nf > 1e-8 and ns > 1e-8:
                out[k] = (ws * (nf / ns)).to(v.dtype)
            else:
                out[k] = v.clone()
        else:
            out[k] = v.clone()
    return out


def _build_tok_byte_lens(tok, vocab_size: int) -> torch.Tensor:
    lens = np.zeros(vocab_size, dtype=np.int32)
    if hasattr(tok, "pb"):
        for i in range(min(vocab_size, len(tok.pb))):
            lens[i] = len(tok.pb[i])
    else:
        for i in range(vocab_size):
            s = tok.id_to_token(i)
            if s is not None:
                lens[i] = len(s.encode("utf-8", errors="ignore"))
    return torch.from_numpy(lens)


def _score_doc_logits(logits: torch.Tensor, seq: torch.Tensor, q_idx: torch.Tensor, tok_blen: torch.Tensor):
    """Return (call_bits, call_bytes, all_bits, all_bytes) on a single sequence."""
    T = int(seq.numel())
    if T <= 1:
        return 0.0, 0.0, 0.0, 0.0
    inv_ln2 = 1.0 / math.log(2.0)

    # Tool-call region BPB (proxy for Dev AgenticBPB)
    call_bits = 0.0
    call_bytes = 0.0
    if q_idx.numel() > 0:
        valid_q = q_idx[q_idx < T - 1]
        if valid_q.numel() > 0:
            tgt_q = seq[valid_q + 1]
            logp_q = F.log_softmax(logits.index_select(0, valid_q).float(), dim=-1)
            nll_q = -logp_q.gather(1, tgt_q[:, None]).squeeze(1)
            call_bits = float(nll_q.sum().item()) * inv_ln2
            call_bytes = float(tok_blen.index_select(0, tgt_q).sum().item())

    # Full-document BPB (diagnostic)
    all_nll = 0.0
    for s0 in range(0, T - 1, 4096):
        s1 = min(T - 1, s0 + 4096)
        all_nll += float(
            F.cross_entropy(logits[s0:s1].float(), seq[s0 + 1 : s1 + 1], reduction="sum").item()
        )
    all_bits = all_nll * inv_ln2
    all_bytes = float(tok_blen.index_select(0, seq[1:]).sum().item())
    return call_bits, call_bytes, all_bits, all_bytes


@torch.no_grad()
def _static_forward_doc(model, rope, ids_1d: torch.Tensor, eos_id: int, eot_id: int):
    """Run static model.hidden + lm_head on a single sequence, returning (h, logits)."""
    T = int(ids_1d.numel())
    ids_2d = ids_1d.unsqueeze(0)
    cu, max_len, pos_ids, doc_keep = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
    cos = rope[0].index_select(0, pos_ids)
    sin = rope[1].index_select(0, pos_ids)
    log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
    sink_local = (~doc_keep) | (ids_1d == eot_id) if eot_id >= 0 else (~doc_keep)
    h = model.hidden(ids_1d, cos, sin, doc_keep, cu, max(1, max_len), log_pos=log_pos, sink_local=sink_local)
    W = model.lm_head.weight.to(h.dtype)
    V = W.shape[0]
    logits = torch.empty((T, V), dtype=torch.float32, device=ids_1d.device)
    for i in range(0, T, 4096):
        logits[i : i + 4096] = (h[i : i + 4096] @ W.t()).float()
    return h, logits


def fit_pointer_distributed(
    model,
    tok,
    rope,
    train_docs_np,
    eos_id: int,
    eot_id: int,
    tc_open: int,
    tc_close: int,
    ptr_eot: int,
    device,
    kind: str = "v2",
    n_heads: int = 4,
    d_head: int = 64,
    gate_hidden: int = 128,
    epochs: int = 2,
    lr: float = 4e-3,
    weight_decay: float = 1e-4,
    max_docs_per_rank: int = 20,
    max_len: int = 32768,
):
    """Fit SessionPointerV1 or SessionPointerV2 on frozen model hidden states across all ranks."""
    rank, world = _dist_info()
    d_model = int(model.c["hidden"])
    if kind == "v1":
        canon, emit = PV2.canon_and_emissions_v1(tok)
        ptr = PV2.SessionPointerV1(d_model, canon, emit).to(device)
    else:
        canon, emit = PV2.canon_and_emissions_v2(tok)
        ptr = PV2.SessionPointerV2(
            d_model, canon, emit, n_heads=n_heads, d_head=d_head, gate_hidden=gate_hidden
        ).to(device)

    # Ensure identical initial parameters across ranks
    if _is_dist():
        for p in ptr.parameters():
            dist.broadcast(p.data, src=0)

    # Shard candidate training docs evenly by token length across ranks
    local_docs = _shard_balanced(train_docs_np, rank, world)[:max_docs_per_rank]
    # Pad count across ranks to avoid collective mismatch if a rank has fewer docs
    n_local = len(local_docs)
    n_steps_epoch = int(_allreduce_sum_f64([float(n_local)], device)[0])
    if n_steps_epoch == 0:
        ptr.eval()
        return ptr
    if _is_dist():
        t_min = torch.tensor([n_local], dtype=torch.int64, device=device)
        dist.all_reduce(t_min, op=dist.ReduceOp.MIN)
        n_use = int(t_min.item())
    else:
        n_use = n_local
    local_docs = local_docs[:n_use]
    if n_use == 0:
        ptr.eval()
        return ptr

    # Pre-cache frozen (h, base_lp_q, q_idx, tgt_q, seq) per local doc on CPU/GPU for fast multi-epoch fitting
    cached = []
    model.eval()
    for arr in local_docs:
        seq_np = np.asarray(arr[:max_len], dtype=np.int64)
        if seq_np.size < 64:
            continue
        seq = torch.from_numpy(seq_np).to(device)
        q_idx = PV2.call_positions(seq, tc_open, tc_close, ptr_eot)
        q_idx = q_idx[q_idx < seq.numel() - 1]
        if q_idx.numel() < 16:
            continue
        with torch.no_grad():
            h, logits = _static_forward_doc(model, rope, seq, eos_id, eot_id)
            base_lp_q = F.log_softmax(logits.index_select(0, q_idx).float(), dim=-1)
        cached.append((
            seq.cpu(),
            h.detach().to(torch.bfloat16).cpu(),
            base_lp_q.detach().to(torch.bfloat16).cpu(),
            q_idx.cpu(),
        ))

    if _is_dist():
        t_c = torch.tensor([len(cached)], dtype=torch.int64, device=device)
        dist.all_reduce(t_c, op=dist.ReduceOp.MIN)
        n_cached = int(t_c.item())
    else:
        n_cached = len(cached)
    if n_cached == 0:
        ptr.eval()
        return ptr
    cached = cached[:n_cached]

    opt = torch.optim.AdamW(ptr.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=weight_decay)
    total_steps = max(1, epochs * n_cached)
    step = 0
    ptr.train()
    for ep in range(epochs):
        order = list(range(n_cached))
        if ep > 0:
            order = order[::-1]
        for idx in order:
            step += 1
            # Cosine decay to 10%
            prog = float(step - 1) / float(max(1, total_steps - 1))
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            seq_c, h_c, lp_c, q_c = cached[idx]
            seq = seq_c.to(device)
            h = h_c.to(device)
            base_lp_q = lp_c.to(device).float()
            q_idx = q_c.to(device)
            tgt = seq[q_idx + 1]

            opt.zero_grad(set_to_none=True)
            nq = int(q_idx.numel())
            q_batch = 1024
            for qb0 in range(0, nq, q_batch):
                qb1 = min(nq, qb0 + q_batch)
                mixed_lp = ptr.forward_positions(
                    h, seq, base_lp_q[qb0:qb1], q_idx[qb0:qb1], chunk=256, base_lp_is_indexed=True
                )
                loss = F.nll_loss(mixed_lp, tgt[qb0:qb1], reduction="sum") / float(max(1, nq))
                loss.backward()
            if _is_dist():
                for p in ptr.parameters():
                    if p.grad is not None:
                        dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
            torch.nn.utils.clip_grad_norm_(ptr.parameters(), 1.0)
            opt.step()

    ptr.eval()
    return ptr


@torch.no_grad()
def _eval_holdout_static(model, rope, holdout_local, eos_id, eot_id, tc_open, tc_close, ptr_eot, tok_blen, device):
    """Evaluate static model on sharded holdout docs; return (call_bpb, all_bpb, cached_static)."""
    cb, cby, ab, aby = 0.0, 0.0, 0.0, 0.0
    cached = []
    for arr in holdout_local:
        seq = torch.from_numpy(np.asarray(arr, dtype=np.int64)).to(device)
        q_idx = PV2.call_positions(seq, tc_open, tc_close, ptr_eot)
        h, logits = _static_forward_doc(model, rope, seq, eos_id, eot_id)
        x1, x2, x3, x4 = _score_doc_logits(logits, seq, q_idx, tok_blen)
        cb += x1
        cby += x2
        ab += x3
        aby += x4
        cached.append((seq, q_idx, h.detach(), logits.detach()))
    cb, cby, ab, aby = _allreduce_sum_f64([cb, cby, ab, aby], device)
    return cb / max(1.0, cby), ab / max(1.0, aby), cached


@torch.no_grad()
def _eval_holdout_pointer_on_cached(ptr, cached, tc_open, tc_close, ptr_eot, tok_blen, device):
    cb, cby, ab, aby = 0.0, 0.0, 0.0, 0.0
    for seq, q_idx, h, logits in cached:
        out = PV2.apply_pointer_to_logits(ptr, h, seq, logits, tc_open, tc_close, ptr_eot)
        x1, x2, x3, x4 = _score_doc_logits(out, seq, q_idx, tok_blen)
        cb += x1
        cby += x2
        ab += x3
        aby += x4
    cb, cby, ab, aby = _allreduce_sum_f64([cb, cby, ab, aby], device)
    return cb / max(1.0, cby), ab / max(1.0, aby)


@torch.no_grad()
def _eval_holdout_ttt(
    model,
    rope,
    holdout_local,
    eos_id,
    eot_id,
    ttt_role_tbl,
    ttt_delim_ids,
    ttt_cfg,
    head_fisher,
    tc_open,
    tc_close,
    ptr_eot,
    tok_blen,
    device,
    ptr=None,
    precomputed=None,
    bij_lut=None,
):
    """Evaluate a TurnCausalTTT config (and optionally +pointer in the SAME pass) on sharded holdout docs.
    Returns (call_bpb, all_bpb, ptr_call_bpb, ptr_all_bpb, dt_s).
    """
    cb, cby, ab, aby = 0.0, 0.0, 0.0, 0.0
    pcb, pcby, pab, paby = 0.0, 0.0, 0.0, 0.0
    t0 = time.perf_counter()
    for i, arr in enumerate(holdout_local):
        seq_cpu = torch.from_numpy(np.asarray(arr, dtype=np.int64))
        seq = seq_cpu.to(device)
        q_idx = PV2.call_positions(seq, tc_open, tc_close, ptr_eot)
        pc = precomputed[i] if precomputed is not None else None
        out_logits, out_h = TT.run_turn_causal_ttt(
            model,
            seq,
            seq_cpu,
            rope,
            eos_id,
            eot_id,
            ttt_role_tbl,
            ttt_delim_ids,
            ttt_cfg,
            head_fisher=head_fisher,
            precomputed=pc,
            bij_lut=bij_lut,
        )
        x1, x2, x3, x4 = _score_doc_logits(out_logits, seq, q_idx, tok_blen)
        cb += x1
        cby += x2
        ab += x3
        aby += x4
        if ptr is not None and tc_open >= 0:
            p_logits = PV2.apply_pointer_to_logits(
                ptr, out_h, seq, out_logits, tc_open, tc_close, ptr_eot
            )
            p1, p2, p3, p4 = _score_doc_logits(p_logits, seq, q_idx, tok_blen)
            pcb += p1
            pcby += p2
            pab += p3
            paby += p4
        else:
            pcb += x1
            pcby += x2
            pab += x3
            paby += x4
    dt = time.perf_counter() - t0
    vals = _allreduce_sum_f64([cb, cby, ab, aby, pcb, pcby, pab, paby], device)
    return (
        vals[0] / max(1.0, vals[1]),
        vals[2] / max(1.0, vals[3]),
        vals[4] / max(1.0, vals[5]),
        vals[6] / max(1.0, vals[7]),
        dt,
    )


@torch.no_grad()
def verify_strict_causality(
    model,
    tok,
    rope,
    sample_arr,
    eos_id: int,
    eot_id: int,
    ttt_cfg: dict,
    ptr,
    head_fisher,
    device,
) -> float:
    """Verify strict future-perturbation causality on a real holdout prefix; return max_diff."""
    T = min(1536, int(len(sample_arr)))
    if T < 128:
        return 0.0
    cut = int(T * 0.65)
    seq1 = torch.from_numpy(np.asarray(sample_arr[:T], dtype=np.int64)).unsqueeze(0).to(device)
    seq2 = seq1.clone()
    V = int(model.c["vocab"])
    seq2[0, cut:] = (seq2[0, cut:] + 137) % max(1, V - 64)
    wrap = M._M(
        model,
        tok,
        device,
        int(model.c["seq_len"]),
        dyn_cfg={"enabled": False},
        head_fisher=head_fisher,
        ttt_cfg=ttt_cfg,
        ptr=ptr,
    )
    l1 = wrap.logits(seq1)[0, :cut]
    l2 = wrap.logits(seq2)[0, :cut]
    return float((l1 - l2).abs().max().item())


def run_post_train_suite(
    model,
    tok,
    rope,
    train_docs_np,
    holdout_docs_np,
    eos_id: int,
    eot_id: int,
    head_fisher,
    device,
    swa_state_dict=None,
    ptr_max_docs_per_rank: int = 20,
    ptr_epochs: int = 2,
    skip_top4_ttt: bool = False,
    ptr_fit_docs_np=None,
):
    """Run full paired holdout ablation + auto-selection:
       1. Final weights vs Tail SWA (picks better base weights)
       2. Fit & ablate SessionPointerV1 (sr-45 baseline) vs SessionPointerV2 (4-head 5-emit match-aware)
          using unseen-repo `ptr_fit_docs_np` when provided (disjoint from ablation `holdout_docs_np`)
       3. Ablate Dual-Timescale Spherical-Tangent + Bijective-Conjugate TurnCausalTTT across
          `head_only`, `last_mlp_head`, and `top4_mlp_o_head`
       4. Combine best TurnCausalTTT + best Pointer and select the overall unseen-repo holdout winner
       5. Verify strict causality on selected configuration.
    Returns (selected_use_swa, best_ptr, best_ptr_kind, best_ttt_cfg, ablation_report).
    """
    rank, world = _dist_info()
    t_suite = time.perf_counter()
    V = int(model.c["vocab"])
    tok_blen = _build_tok_byte_lens(tok, V).to(device)
    ttt_role_tbl = TT.build_ttt_role_table(tok, eos_id, model.c.get("bos_id", M.BOS_ID))
    ttt_delim_ids = TT.build_ttt_delim_set(tok, eos_id)
    tc_open = int(ttt_role_tbl["tc_open"])
    tc_close = int(ttt_role_tbl["tc_close"])
    ptr_eot = int(ttt_role_tbl["eot_id"])
    _, bij_np, _, _ = M.build_transducer_conjugate_tables(tok, V)
    bij_lut = torch.from_numpy(bij_np).to(device=device, dtype=torch.long) if bool((bij_np >= 0).any()) else None

    ptr_source_docs = ptr_fit_docs_np if (ptr_fit_docs_np is not None and len(ptr_fit_docs_np) >= world) else train_docs_np
    ptr_on_unseen = ptr_source_docs is ptr_fit_docs_np

    # Shard holdout docs evenly by token length across ranks (prevents NCCL skew)
    max_h = (len(holdout_docs_np) // world) * world if world > 1 and len(holdout_docs_np) >= world else len(holdout_docs_np)
    holdout_use = holdout_docs_np[:max_h]
    holdout_local = _shard_balanced(holdout_use, rank, world)
    report = {
        "n_holdout_docs": len(holdout_use),
        "n_ptr_fit_docs": len(ptr_source_docs),
        "ptr_fit_unseen_repo": bool(ptr_on_unseen),
        "arms": {},
    }
    if rank == 0:
        print(
            f"[ablation] post_suite: n_holdout={len(holdout_use)} n_ptr_fit={len(ptr_source_docs)} "
            f"(unseen_repo={ptr_on_unseen}) bij_pairs={int((bij_np >= 0).sum()) // 2}",
            flush=True,
        )

    # 1. Static Final vs Tail SWA
    bpb_final, all_final, cached_final = _eval_holdout_static(
        model, rope, holdout_local, eos_id, eot_id, tc_open, tc_close, ptr_eot, tok_blen, device
    )
    report["arms"]["static_final"] = {"call_bpb": round(bpb_final, 6), "all_bpb": round(all_final, 6)}
    if rank == 0:
        print(f"[ablation] static_final     : call_bpb={bpb_final:.5f}  all_bpb={all_final:.5f}", flush=True)

    use_swa = False
    swa_mode = "final"
    cached_base = cached_final
    base_bpb = bpb_final
    if swa_state_dict is not None:
        final_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(swa_state_dict)
        model._ws_dirty = True
        bpb_swa, all_swa, cached_swa = _eval_holdout_static(
            model, rope, holdout_local, eos_id, eot_id, tc_open, tc_close, ptr_eot, tok_blen, device
        )
        report["arms"]["static_swa"] = {"call_bpb": round(bpb_swa, 6), "all_bpb": round(all_swa, 6)}
        if rank == 0:
            print(
                f"[ablation] static_swa       : call_bpb={bpb_swa:.5f}  all_bpb={all_swa:.5f}  "
                f"(delta={bpb_swa - bpb_final:+.5f})",
                flush=True,
            )

        hb_sd = _make_hyperball_swa_sd(swa_state_dict, final_sd)
        model.load_state_dict(hb_sd)
        model._ws_dirty = True
        bpb_hb, all_hb, cached_hb = _eval_holdout_static(
            model, rope, holdout_local, eos_id, eot_id, tc_open, tc_close, ptr_eot, tok_blen, device
        )
        report["arms"]["static_swa_hb"] = {"call_bpb": round(bpb_hb, 6), "all_bpb": round(all_hb, 6)}
        if rank == 0:
            print(
                f"[ablation] static_swa_hb    : call_bpb={bpb_hb:.5f}  all_bpb={all_hb:.5f}  "
                f"(delta={bpb_hb - bpb_final:+.5f})",
                flush=True,
            )

        best_cand = min(
            [(bpb_final, "final"), (bpb_swa, "swa_linear"), (bpb_hb, "swa_hyperball")],
            key=lambda x: x[0],
        )
        if best_cand[1] == "swa_hyperball" and bpb_hb < bpb_final - 1e-5:
            use_swa = True
            swa_mode = "swa_hyperball"
            cached_base = cached_hb
            base_bpb = bpb_hb
        elif best_cand[1] == "swa_linear" and bpb_swa < bpb_final - 1e-5:
            use_swa = True
            swa_mode = "swa_linear"
            model.load_state_dict(swa_state_dict)
            model._ws_dirty = True
            cached_base = cached_swa
            base_bpb = bpb_swa
        else:
            model.load_state_dict(final_sd)
            model._ws_dirty = True
        report["swa_mode"] = swa_mode
        del final_sd, hb_sd, cached_swa, cached_hb

    # 2. Fit & ablate PointerV1 (baseline) vs PointerV2 (multi-head 5-emit match-aware)
    t_p1 = time.perf_counter()
    ptr_v1 = fit_pointer_distributed(
        model, tok, rope, ptr_source_docs, eos_id, eot_id, tc_open, tc_close, ptr_eot, device,
        kind="v1", epochs=ptr_epochs, lr=5e-3, max_docs_per_rank=ptr_max_docs_per_rank,
    )
    bpb_p1, all_p1 = _eval_holdout_pointer_on_cached(
        ptr_v1, cached_base, tc_open, tc_close, ptr_eot, tok_blen, device
    )
    report["arms"]["static_ptr_v1"] = {
        "call_bpb": round(bpb_p1, 6), "all_bpb": round(all_p1, 6), "fit_s": round(time.perf_counter() - t_p1, 2)
    }
    if rank == 0:
        print(
            f"[ablation] + PointerV1 (sr45): call_bpb={bpb_p1:.5f}  all_bpb={all_p1:.5f}  "
            f"(delta={bpb_p1 - base_bpb:+.5f}, {time.perf_counter() - t_p1:.1f}s)",
            flush=True,
        )

    t_p2 = time.perf_counter()
    ptr_v2 = fit_pointer_distributed(
        model, tok, rope, ptr_source_docs, eos_id, eot_id, tc_open, tc_close, ptr_eot, device,
        kind="v2", n_heads=2, d_head=64, gate_hidden=64,
        epochs=ptr_epochs, lr=4e-3, max_docs_per_rank=ptr_max_docs_per_rank,
    )
    bpb_p2, all_p2 = _eval_holdout_pointer_on_cached(
        ptr_v2, cached_base, tc_open, tc_close, ptr_eot, tok_blen, device
    )
    report["arms"]["static_ptr_v2"] = {
        "call_bpb": round(bpb_p2, 6), "all_bpb": round(all_p2, 6), "fit_s": round(time.perf_counter() - t_p2, 2)
    }
    if rank == 0:
        print(
            f"[ablation] + PointerV2 (ours): call_bpb={bpb_p2:.5f}  all_bpb={all_p2:.5f}  "
            f"(delta={bpb_p2 - base_bpb:+.5f}, vs V1={bpb_p2 - bpb_p1:+.5f}, {time.perf_counter() - t_p2:.1f}s)",
            flush=True,
        )

    # Free static cache before TTT to save VRAM
    del cached_base
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    best_ptr = None
    best_ptr_kind = "none"
    best_static_bpb = base_bpb
    if bpb_p2 < best_static_bpb - 2e-4 and bpb_p2 <= bpb_p1 + 1e-4:
        best_ptr = ptr_v2
        best_ptr_kind = "v2"
        best_static_bpb = bpb_p2
    elif bpb_p1 < best_static_bpb - 2e-4:
        best_ptr = ptr_v1
        best_ptr_kind = "v1"
        best_static_bpb = bpb_p1

    # 3. Precompute frozen hidden states ONCE per holdout doc for fast head_only / last_mlp_head TTT sweeps
    pre_last_mlp = []
    for arr in holdout_local:
        seq = torch.from_numpy(np.asarray(arr, dtype=np.int64)).to(device)
        cu, max_len, pos_ids, doc_keep = M.doc_boundaries_and_pos(seq.unsqueeze(0), eos_id=eos_id)
        cos = rope[0].index_select(0, pos_ids)
        sin = rope[1].index_select(0, pos_ids)
        log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
        sink_local = (~doc_keep) | (seq == eot_id) if eot_id >= 0 else (~doc_keep)
        x_mid_last = model.hidden_before_last_mlp(
            seq, cos, sin, doc_keep, cu, max(1, max_len), log_pos=log_pos, sink_local=sink_local
        )
        h_static = model.hidden(
            seq, cos, sin, doc_keep, cu, max(1, max_len), log_pos=log_pos, sink_local=sink_local
        )
        pre_last_mlp.append({"x_mid_last": x_mid_last.detach(), "h_static": h_static.detach()})

    # 3a. head_only Per-Row Spherical Online Krause-RMS (clean 2TS & 3TS+conj across c256/c512, zero-sync)
    head_cands = [
        {"name": "ttt_head_2ts_c256",      "enabled": True, "scope": "head_only", "spherical_head": True, "per_row_rms": True, "conj_alpha": 0.00, "eta_head_ultra": 0.00, "eta_head_fast": 0.34, "lam_head_fast": 0.085, "eta_head_slow": 0.12, "lam_head_slow": 0.006, "max_row_step": 0.35, "max_rel_head": 0.28, "c_min": 128, "c_max": 256},
        {"name": "ttt_head_2ts_c512",      "enabled": True, "scope": "head_only", "spherical_head": True, "per_row_rms": True, "conj_alpha": 0.00, "eta_head_ultra": 0.00, "eta_head_fast": 0.38, "lam_head_fast": 0.110, "eta_head_slow": 0.15, "lam_head_slow": 0.010, "max_row_step": 0.35, "max_rel_head": 0.30, "c_min": 256, "c_max": 512},
        {"name": "ttt_head_3ts_c256_conj", "enabled": True, "scope": "head_only", "spherical_head": True, "per_row_rms": True, "conj_alpha": 0.14, "eta_head_ultra": 0.24, "lam_head_ultra": 0.40, "eta_head_fast": 0.34, "lam_head_fast": 0.110, "eta_head_slow": 0.14, "lam_head_slow": 0.008, "max_row_step": 0.35, "max_rel_head": 0.30, "c_min": 128, "c_max": 256},
        {"name": "ttt_head_3ts_c512_conj", "enabled": True, "scope": "head_only", "spherical_head": True, "per_row_rms": True, "conj_alpha": 0.14, "eta_head_ultra": 0.26, "lam_head_ultra": 0.45, "eta_head_fast": 0.36, "lam_head_fast": 0.130, "eta_head_slow": 0.16, "lam_head_slow": 0.012, "max_row_step": 0.35, "max_rel_head": 0.30, "c_min": 256, "c_max": 512},
    ]
    # 3b. last_mlp_head Per-Row Spherical 2TS/3TS + Last-SwiGLU TTT (zero KV-staleness, c256/c512 fast scoring)
    last_mlp_cands = [
        {"name": "ttt_lmlp_2ts_c256",      "enabled": True, "scope": "last_mlp_head", "spherical_head": True, "per_row_rms": True, "conj_alpha": 0.00, "eta_trunk": 0.0005, "lam_trunk": 0.020, "max_rel_trunk": 0.045, "eta_head_ultra": 0.00, "eta_head_fast": 0.34, "lam_head_fast": 0.085, "eta_head_slow": 0.12, "lam_head_slow": 0.006, "max_row_step": 0.35, "max_rel_head": 0.28, "c_min": 128, "c_max": 256},
        {"name": "ttt_lmlp_2ts_c512",      "enabled": True, "scope": "last_mlp_head", "spherical_head": True, "per_row_rms": True, "conj_alpha": 0.00, "eta_trunk": 0.0008, "lam_trunk": 0.025, "max_rel_trunk": 0.055, "eta_head_ultra": 0.00, "eta_head_fast": 0.38, "lam_head_fast": 0.110, "eta_head_slow": 0.15, "lam_head_slow": 0.010, "max_row_step": 0.35, "max_rel_head": 0.30, "c_min": 256, "c_max": 512},
        {"name": "ttt_lmlp_3ts_c512_conj", "enabled": True, "scope": "last_mlp_head", "spherical_head": True, "per_row_rms": True, "conj_alpha": 0.14, "eta_trunk": 0.0008, "lam_trunk": 0.025, "max_rel_trunk": 0.055, "eta_head_ultra": 0.26, "lam_head_ultra": 0.45, "eta_head_fast": 0.36, "lam_head_fast": 0.130, "eta_head_slow": 0.16, "lam_head_slow": 0.012, "max_row_step": 0.35, "max_rel_head": 0.30, "c_min": 256, "c_max": 512},
    ]

    best_ttt_cfg = {"enabled": False}
    best_ttt_only_bpb = base_bpb
    best_ttt_joint_bpb = best_static_bpb
    best_ttt_name = "none"

    for cand in head_cands + last_mlp_cands:
        cb, ab, cb_p, _, dt = _eval_holdout_ttt(
            model, rope, holdout_local, eos_id, eot_id, ttt_role_tbl, ttt_delim_ids, cand, head_fisher,
            tc_open, tc_close, ptr_eot, tok_blen, device, ptr=best_ptr, precomputed=pre_last_mlp, bij_lut=bij_lut,
        )
        report["arms"][cand["name"]] = {
            "call_bpb": round(cb, 6),
            "all_bpb": round(ab, 6),
            "with_ptr_call_bpb": round(cb_p, 6),
            "eval_s": round(dt, 2),
        }
        if rank == 0:
            print(
                f"[ablation] {cand['name']:22s}: call_bpb={cb:.5f} (d={cb - base_bpb:+.5f})  "
                f"+ptr={cb_p:.5f} (d_ptr={cb_p - best_static_bpb:+.5f})  [{dt:.1f}s]",
                flush=True,
            )
        if cb_p < best_ttt_joint_bpb - 5e-4:
            best_ttt_joint_bpb = cb_p
            best_ttt_only_bpb = cb
            best_ttt_cfg = {k: v for k, v in cand.items() if k != "name"}
            best_ttt_name = cand["name"]

    del pre_last_mlp
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3c. top4_mlp_o_head split-trunk TTT candidates (adapts top 4 layers' w_o + SwiGLU + Dual-TS Spherical lm_head)
    L = len(model.layers)
    n_top = min(4, L - (L // 2))
    if not skip_top4_ttt and n_top >= 2:
        split_layer = L - n_top
        pre_top = []
        for arr in holdout_local:
            seq = torch.from_numpy(np.asarray(arr, dtype=np.int64)).to(device)
            cu, max_len, pos_ids, doc_keep = M.doc_boundaries_and_pos(seq.unsqueeze(0), eos_id=eos_id)
            cos = rope[0].index_select(0, pos_ids)
            sin = rope[1].index_select(0, pos_ids)
            log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
            sink_local = (~doc_keep) | (seq == eot_id) if eot_id >= 0 else (~doc_keep)
            x_sp, x0, enc_skips, dk_f, lp_f, sg, sl = model.hidden_prefix(
                seq, cos, sin, doc_keep, cu, max(1, max_len), split_layer, log_pos=log_pos, sink_local=sink_local
            )
            pre_top.append({
                "x_split": x_sp.detach(),
                "x0": x0.detach(),
                "enc_skips": [s.detach() for s in enc_skips],
                "dk_flat": dk_f,
                "lp_flat": lp_f,
                "sink_global": sg,
                "sink_loc": sl,
            })

        top_cands = [
            {"name": f"ttt_top{n_top}_sph_low", "enabled": True, "scope": "top_mlp_o_head", "n_top": n_top, "spherical_head": True, "conj_alpha": 0.25, "eta_trunk": 0.00040, "eta_head_fast": 0.0018, "lam_head_fast": 0.08, "eta_head_slow": 0.0007, "lam_head_slow": 0.005, "lam_trunk": 0.015, "max_rel_trunk": 0.035, "max_row_step": 0.025, "max_rel_head": 0.12, "c_min": 256, "c_max": 512},
            {"name": f"ttt_top{n_top}_sph_med", "enabled": True, "scope": "top_mlp_o_head", "n_top": n_top, "spherical_head": True, "conj_alpha": 0.25, "eta_trunk": 0.00065, "eta_head_fast": 0.0024, "lam_head_fast": 0.08, "eta_head_slow": 0.0010, "lam_head_slow": 0.005, "lam_trunk": 0.020, "max_rel_trunk": 0.045, "max_row_step": 0.028, "max_rel_head": 0.13, "c_min": 256, "c_max": 512},
        ]
        for cand in top_cands:
            cb, ab, cb_p, _, dt = _eval_holdout_ttt(
                model, rope, holdout_local, eos_id, eot_id, ttt_role_tbl, ttt_delim_ids, cand, head_fisher,
                tc_open, tc_close, ptr_eot, tok_blen, device, ptr=best_ptr, precomputed=pre_top, bij_lut=bij_lut,
            )
            report["arms"][cand["name"]] = {
                "call_bpb": round(cb, 6),
                "all_bpb": round(ab, 6),
                "with_ptr_call_bpb": round(cb_p, 6),
                "eval_s": round(dt, 2),
            }
            if rank == 0:
                print(
                    f"[ablation] {cand['name']:22s}: call_bpb={cb:.5f} (d={cb - base_bpb:+.5f})  "
                    f"+ptr={cb_p:.5f} (d_ptr={cb_p - best_static_bpb:+.5f})  [{dt:.1f}s]",
                    flush=True,
                )
            # Require >= 0.0008 improvement over fast last_mlp_head to justify slower top4 scoring
            margin = 0.0008 if best_ttt_cfg.get("scope") == "last_mlp_head" else 0.0005
            if cb_p < best_ttt_joint_bpb - margin:
                best_ttt_joint_bpb = cb_p
                best_ttt_only_bpb = cb
                best_ttt_cfg = {k: v for k, v in cand.items() if k != "name"}
                best_ttt_name = cand["name"]

        del pre_top
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Final selection check: only enable TTT if it genuinely beats static(+ptr) by >= 0.0008
    if best_ttt_cfg.get("enabled", False) and (best_static_bpb - best_ttt_joint_bpb) < 0.0008:
        if rank == 0:
            print(
                f"[ablation] Disabling TTT: gain {best_static_bpb - best_ttt_joint_bpb:+.5f} < 0.0008 threshold",
                flush=True,
            )
        best_ttt_cfg = {"enabled": False}
        best_ttt_name = "none"
        best_ttt_joint_bpb = best_static_bpb

    # Also verify whether best_ptr helps ON TOP of selected TTT
    if best_ttt_cfg.get("enabled", False) and best_ptr is not None:
        if best_ttt_only_bpb < best_ttt_joint_bpb - 1e-4:
            if rank == 0:
                print(
                    f"[ablation] Dropping pointer on top of TTT: ttt_only={best_ttt_only_bpb:.5f} < joint={best_ttt_joint_bpb:.5f}",
                    flush=True,
                )
            best_ptr = None
            best_ptr_kind = "none"

    # Strict causality self-check on rank 0 before shipping!
    causal_diff = 0.0
    if rank == 0 and len(holdout_use) > 0:
        causal_diff = verify_strict_causality(
            model, tok, rope, holdout_use[0], eos_id, eot_id, best_ttt_cfg, best_ptr, head_fisher, device
        )
        print(
            f"[ablation] SELECTED: swa={use_swa} ptr={best_ptr_kind} ttt={best_ttt_name} "
            f"holdout_call_bpb={min(best_static_bpb, best_ttt_joint_bpb):.5f} "
            f"causal_max_diff={causal_diff:.3e} total_post_s={time.perf_counter() - t_suite:.1f}s",
            flush=True,
        )
        if causal_diff > 5e-4:
            print("[ablation] WARNING: causal_diff > 5e-4, falling back to static+ptr!", flush=True)
            best_ttt_cfg = {"enabled": False}
            best_ttt_name = "none"

    if _is_dist():
        # Broadcast any rank-0 safety fallback decision
        en_t = torch.tensor([1 if best_ttt_cfg.get("enabled", False) else 0], dtype=torch.int64, device=device)
        dist.broadcast(en_t, src=0)
        if int(en_t.item()) == 0:
            best_ttt_cfg = {"enabled": False}
            best_ttt_name = "none"

    report["selected"] = {
        "use_swa": use_swa,
        "ptr_kind": best_ptr_kind,
        "ttt_name": best_ttt_name,
        "ttt_cfg": best_ttt_cfg,
        "causal_max_diff": causal_diff,
        "post_train_s": round(time.perf_counter() - t_suite, 2),
    }
    return use_swa, best_ptr, best_ptr_kind, best_ttt_cfg, report
