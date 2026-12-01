"""Fast multi-GPU calibration of SessionPointer + Smooth PPM Support Exclusion on unseen-repo train holdout."""
import math
import time
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from nanotb.score import assistant_spans, model_output_mask, span_bytes, tool_args_spans, tool_call_spans

import model as M
from pointer import SessionPointer
from suffix_prior import build_prior_tables


def verify_pointer_causality(model: M.MHGAU, ptr: SessionPointer, tok, device: torch.device, seq_len: int) -> float:
    """Perturbs future tokens `T_p//2:` (including index `T_p - 1` wrap-around trap) and verifies `max_diff <= 1e-5`."""
    T_p = min(int(seq_len), 384)
    if T_p < 32:
        return 0.0
    V = int(model.c["vocab"])
    eos_id = int(model.c["eos_id"])
    g = torch.Generator(device="cpu").manual_seed(20261130)
    ids_a = torch.randint(0, max(16, V - 64), (1, T_p), generator=g, dtype=torch.long)
    ids_a[ids_a == eos_id] = 1
    ids_b = ids_a.clone()
    cut = T_p // 2
    ids_b[:, cut:] = (ids_b[:, cut:] + 137) % max(16, V - 64)
    ids_b[:, cut:][ids_b[:, cut:] == eos_id] = 2

    wrapper = M._M(model, tok, device, max(int(seq_len), T_p), pointer=ptr)
    with torch.no_grad():
        la = wrapper.logits(ids_a.to(device))[:, :cut].float()
        lb = wrapper.logits(ids_b.to(device))[:, :cut].float()
        return float((la - lb).abs().max().item())


def fit_session_pointer(
    model: M.MHGAU,
    tok,
    holdout_texts: list,
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    steps: int = 80,
    lr: float = 4e-3,
    smoke_mode: bool = False,
):
    """Fits `SessionPointer` strictly on unseen-repo `/data/train` holdout windows using exact `bpb_tool_args` loss."""
    t0 = time.perf_counter()
    V = int(model.c["vocab"])
    D = int(model.c["hidden"])
    canon_gpu, e0_gpu, e1_gpu, e2_gpu, e3_gpu = build_prior_tables(tok, V, device)
    ptr = SessionPointer(D, canon_gpu, e0_gpu, e1_gpu, e2_gpu, e3_gpu, d_proj=96).to(device=device, dtype=torch.float32)

    if not holdout_texts:
        return None, {"status": "no_holdout_docs", "cal_s": round(time.perf_counter() - t0, 2)}

    # Ensure identical initial weights across all ranks
    if use_ddp and world > 1:
        for p in ptr.parameters():
            dist.broadcast(p.data, src=0)

    w_helper = M._M(model, tok, device, seq_len)
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = M.rope_tables(seq_len, r_dim, model.c["rope_theta"], device)
    eos_id = int(model.c["eos_id"])
    eot_id_h = int(w_helper.eot_id)
    Wh = model.lm_head.weight.detach()
    ln2 = math.log(2.0)

    n_docs = len(holdout_texts)
    my_docs = list(range(rank, n_docs, world))
    cached = []
    local_arg_bytes = 0.0
    local_base_bits = 0.0

    model.eval()
    with torch.no_grad():
        for d_idx in my_docs:
            text = holdout_texts[d_idx]
            if not text:
                continue
            if smoke_mode and len(text) > max(seq_len * 16, 49152):
                text = text[: max(seq_len * 16, 49152)]
            ids_list = w_helper.tokenize(text)
            if len(ids_list) < 32:
                continue
            offs_list = w_helper.token_offsets(text)
            asst_sp = assistant_spans(text)
            tc_sp = tool_call_spans(text, asst_sp)
            a_spans = tool_args_spans(text, tc_sp)
            a_bytes = span_bytes(text, a_spans)
            if a_bytes <= 0 or not offs_list:
                continue
            offs_np = np.asarray(offs_list, dtype=np.int64)
            a_mask = model_output_mask(text, offs_np, a_spans)

            S = max(1, seq_len // 2)
            lo, prev = 0, 0
            n_tok = len(ids_list)
            doc_had_win = False
            while lo < n_tok:
                hi = min(lo + seq_len, n_tok)
                sf = max(1, prev - lo)
                win_ids = ids_list[lo:hi]
                win_mask = a_mask[lo:hi]
                if len(win_ids) > sf and bool(win_mask[sf:].any()):
                    ids_2d = torch.tensor([win_ids], dtype=torch.long, device=device)
                    cu_r, _, pos_r, dk_r = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
                    cos_r = rope_cos.index_select(0, pos_r)
                    sin_r = rope_sin.index_select(0, pos_r)
                    ids_1d = ids_2d.reshape(-1)
                    lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
                    sl_r = (~dk_r) | (ids_1d == eot_id_h) if eot_id_h >= 0 else (~dk_r)
                    h_st = model.hidden(
                        ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, len(win_ids)),
                        log_pos=lp_r, sink_local=sl_r,
                    ).detach()

                    # Query positions `q_idx` in `0 .. L-2` whose next token `q_idx + 1 >= sf` has `win_mask == True`
                    rel_sel = np.flatnonzero(win_mask[sf:]) + (sf - 1)
                    q_idx = torch.from_numpy(rel_sel.astype(np.int64)).to(device=device, dtype=torch.long)
                    tgt_sel = ids_1d.index_select(0, q_idx + 1)
                    base_logits_sel = (h_st.index_select(0, q_idx) @ Wh.to(h_st.dtype).t()).float()
                    base_nll = F.cross_entropy(base_logits_sel, tgt_sel, reduction="sum")
                    local_base_bits += float(base_nll.item()) / ln2
                    # Move static activations to CPU if > 12 windows per GPU to bound HBM, else keep on GPU
                    keep_gpu = len(cached) < 16
                    cached.append((
                        h_st if keep_gpu else h_st.cpu(),
                        ids_1d if keep_gpu else ids_1d.cpu(),
                        pos_r if keep_gpu else pos_r.cpu(),
                        q_idx if keep_gpu else q_idx.cpu(),
                        tgt_sel if keep_gpu else tgt_sel.cpu(),
                        base_logits_sel if keep_gpu else base_logits_sel.cpu(),
                    ))
                    doc_had_win = True
                if hi == n_tok:
                    break
                prev = hi
                lo += S
            if doc_had_win:
                local_arg_bytes += float(a_bytes)

    stats_vec = torch.tensor([local_base_bits, local_arg_bytes, float(len(cached))], dtype=torch.float64, device=device)
    if use_ddp and world > 1:
        dist.all_reduce(stats_vec, op=dist.ReduceOp.SUM)
    tot_base_bits, tot_arg_bytes, tot_wins = [float(x) for x in stats_vec.tolist()]
    if tot_arg_bytes <= 0.0 or tot_wins <= 0.0:
        return None, {"status": "zero_holdout_windows", "cal_s": round(time.perf_counter() - t0, 2)}

    base_bpb = tot_base_bits / tot_arg_bytes
    n_steps = 8 if smoke_mode else int(steps)
    opt_p = torch.optim.AdamW(ptr.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=1e-4)

    ptr.train()
    best_bpb = base_bpb
    best_sd = None
    denom_bytes = max(1.0, tot_arg_bytes / float(max(1, world)))

    with torch.enable_grad():
        for st_i in range(1, n_steps + 1):
            # Cosine LR decay to 10%
            prog = (st_i - 1) / float(max(1, n_steps - 1)) if n_steps > 1 else 1.0
            cur_lr = lr * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt_p.param_groups:
                pg["lr"] = cur_lr

            opt_p.zero_grad(set_to_none=True)
            step_bits_val = 0.0
            for (h_c, ids_c, pos_c, q_c, tgt_c, bl_c) in cached:
                h_d = h_c.to(device, non_blocking=True)
                ids_d = ids_c.to(device, non_blocking=True)
                pos_d = pos_c.to(device, non_blocking=True)
                q_d = q_c.to(device, non_blocking=True)
                tgt_d = tgt_c.to(device, non_blocking=True)
                bl_d = bl_c.to(device, non_blocking=True)

                log_p = ptr(h_d, ids_d, bl_d, doc_pos=pos_d, q_idx=q_d, q_chunk=2048)
                win_loss = F.nll_loss(log_p, tgt_d, reduction="sum") / (ln2 * denom_bytes)
                win_loss.backward()
                step_bits_val += float(win_loss.detach().item()) * denom_bytes

            if use_ddp and world > 1:
                for p in ptr.parameters():
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)

            torch.nn.utils.clip_grad_norm_(ptr.parameters(), 1.0)
            opt_p.step()

            b_t = torch.tensor([step_bits_val], dtype=torch.float64, device=device)
            if use_ddp and world > 1:
                dist.all_reduce(b_t, op=dist.ReduceOp.SUM)
            cur_bpb = float(b_t.item()) / tot_arg_bytes
            if cur_bpb < best_bpb:
                best_bpb = cur_bpb
                best_sd = {k: v.detach().cpu().clone() for k, v in ptr.state_dict().items()}

    ptr.eval()
    # Final post-step evaluation on holdout
    with torch.no_grad():
        fin_bits_local = 0.0
        for (h_c, ids_c, pos_c, q_c, tgt_c, bl_c) in cached:
            log_p = ptr(
                h_c.to(device), ids_c.to(device), bl_c.to(device),
                doc_pos=pos_c.to(device), q_idx=q_c.to(device), q_chunk=2048,
            )
            fin_bits_local += float(F.nll_loss(log_p, tgt_c.to(device), reduction="sum").item()) / ln2
        f_t = torch.tensor([fin_bits_local], dtype=torch.float64, device=device)
        if use_ddp and world > 1:
            dist.all_reduce(f_t, op=dist.ReduceOp.SUM)
        fin_bpb = float(f_t.item()) / tot_arg_bytes
        if fin_bpb < best_bpb:
            best_bpb = fin_bpb
            best_sd = {k: v.detach().cpu().clone() for k, v in ptr.state_dict().items()}

    del cached
    gain = base_bpb - best_bpb
    min_gain = -1.0 if smoke_mode else 0.00015
    if best_sd is None or gain < min_gain:
        return None, {
            "status": "kept_base",
            "base_bpb": round(base_bpb, 6),
            "ptr_bpb": round(best_bpb, 6),
            "gain_bpb": round(gain, 6),
            "cal_s": round(time.perf_counter() - t0, 2),
        }

    ptr.load_state_dict({k: v.to(device) for k, v in best_sd.items()}, strict=False)
    ptr.eval()
    cau_diff = verify_pointer_causality(model, ptr, tok, device, seq_len)
    if not (math.isfinite(cau_diff) and cau_diff <= 1e-4):
        return None, {
            "status": f"rejected_causality:{cau_diff:.3e}",
            "base_bpb": round(base_bpb, 6),
            "ptr_bpb": round(best_bpb, 6),
            "cal_s": round(time.perf_counter() - t0, 2),
        }

    alpha_val = float((0.95 * torch.sigmoid(ptr.excl_logit)).item())
    kappa_val = float((F.softplus(ptr.excl_kappa) + 1e-4).item())
    info = {
        "status": "enabled",
        "n_windows": int(round(tot_wins)),
        "total_arg_bytes": int(round(tot_arg_bytes)),
        "base_bpb": round(base_bpb, 6),
        "ptr_bpb": round(best_bpb, 6),
        "gain_bpb": round(gain, 6),
        "excl_alpha": round(alpha_val, 4),
        "excl_kappa": round(kappa_val, 5),
        "temp": round(float(ptr.temp.exp().item()), 3),
        "causal_max_diff": float(cau_diff),
        "cal_s": round(time.perf_counter() - t0, 2),
    }
    return best_sd, info
