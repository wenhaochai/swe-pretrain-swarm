"""Zero-Staleness Post-Attention Final-MoE + Head Spherical Dynamic Evaluation (`PostAttnTTT`).

Groundings (`DIGEST_01.md` §6 & peer lessons):
- Krause et al. (2017, arXiv:1709.07432; 2019, arXiv:1904.08378) — causal dynamic evaluation with weight pullback.
- Bansal et al. (2025, arXiv:2512.13898) — per-instance test-time gradient adaptation over long contexts.
- Avoids per-row `1/median(grms)` rare-token explosion (`sr-44` `#ef92280`) via global Frobenius normalization,
  and avoids unfused `[V, D]` HBM sweeps (`sr-01` `#b8409b3`) via analytic `[C, C]` Gram Frobenius norm + single `addmm_`.
"""

import math
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import model as M
import triton_kernels as TK


def _build_chunk_schedule(ids_cpu_list, chunk: int, eos_id: int):
    """Pure-CPU chunk schedule `(a, b, has_eos, s0)` with zero GPU->CPU syncs."""
    T = len(ids_cpu_list)
    C = max(16, int(chunk))
    sched = []
    for a in range(0, T, C):
        b = min(T, a + C)
        has_eos = False
        s0 = a
        if eos_id >= 0 and b < T:
            for k in range(b - 1, a - 1, -1):
                if ids_cpu_list[k] == eos_id:
                    has_eos = True
                    s0 = k + 1
                    break
        sched.append((a, b, has_eos, s0))
    return sched


def post_attn_ttt_sequence(
    model,
    x_pre_moe: torch.Tensor,
    ids_1d: torch.Tensor,
    ids_cpu_list,
    cand_ids: torch.Tensor,
    copy_feat: torch.Tensor,
    role_ids: torch.Tensor,
    eos_id: int,
    ttt_cfg: dict,
) -> torch.Tensor:
    """Runs chunked causal adaptation of `(blk[-1].moe, model.norm, model.lm_head)` after a single 32K attention pass.

    Returns normalized `SignedBayesCopy` log-probabilities `[T, V]` (`logsumexp == 0.0`, `causal_max_diff == 0.0`).
    """
    T = ids_1d.shape[0]
    V, D = model.lm_head.weight.shape
    dev = x_pre_moe.device
    dt = x_pre_moe.dtype
    eps = float(model.c["eps"])

    chunk = int(ttt_cfg.get("chunk", 512))
    eta_head = float(ttt_cfg.get("eta_head", 0.0))
    eta_moe = float(ttt_cfg.get("eta_moe", 0.0))
    pull = float(ttt_cfg.get("pull", 0.02))
    w_ctx = float(ttt_cfg.get("w_ctx", 0.30))

    moe = model.layers[-1].moe if (len(model.layers) > 0 and model.layers[-1].moe is not None) else None
    adapt_moe = (eta_moe > 0.0) and (moe is not None)
    use_triton_norm = TK._use_triton(x_pre_moe) and dt == torch.bfloat16

    W_head_0 = model.lm_head.weight.detach().float()
    W_head_0_dt = model.lm_head.weight.detach().to(dt)
    W_head_f = W_head_0.clone()

    if adapt_moe:
        gush_0 = moe.w_gu_sh.detach().float()
        dsh_0 = moe.w_d_sh.detach().float()
        gue_0 = torch.stack([p.detach().float() for p in moe.w_gu_exp], dim=0).contiguous()
        de_0 = torch.stack([p.detach().float() for p in moe.w_d_exp], dim=0).contiguous()
        norm_0 = model.norm.detach().float()

        gush_f = gush_0.clone()
        dsh_f = dsh_0.clone()
        gue_f = gue_0.clone()
        de_f = de_0.clone()
        norm_f = norm_0.clone()

    lm_out = torch.empty((T, V), dtype=torch.float32, device=dev)
    neg_ones = torch.full((chunk, 1), -1.0, dtype=torch.float32, device=dev)
    sched = _build_chunk_schedule(ids_cpu_list, chunk=chunk, eos_id=eos_id)

    for a, b, has_eos, s0 in sched:
        with torch.no_grad():
            if moe is not None:
                mv_dt = (
                    (gush_f.to(dt), dsh_f.to(dt), gue_f.to(dt), de_f.to(dt))
                    if adapt_moe
                    else None
                )
                x_post_c = moe(
                    x_pre_moe[a:b],
                    role_ids[a:b],
                    copy_feat[a:b],
                    moe_views=mv_dt,
                )
            else:
                x_post_c = x_pre_moe[a:b]

            cur_norm = norm_f if adapt_moe else model.norm
            h_c = (
                TK.fused_rms_norm(x_post_c, cur_norm, eps)
                if use_triton_norm
                else M.rms_norm(x_post_c, cur_norm, eps)
            )
            z_base_c = (h_c @ W_head_f.to(dt).t()).float()

            if model.copy_head is not None and copy_feat is not None and cand_ids is not None:
                gl_c, dv_c = model.copy_head(h_c, copy_feat[a:b], role_ids[a:b], cand_ids[a:b])
                lm_c = M.mix_signed_bayes_logits(
                    z_base_c, gl_c, dv_c, cand_ids[a:b], bf16_veto_round=h_c.is_cuda
                )
            else:
                gl_c, dv_c = None, None
                lm_c = F.log_softmax(z_base_c, dim=-1)
            lm_out[a:b] = lm_c

            if b >= T:
                break

            if has_eos:
                W_head_f.copy_(W_head_0)
                if adapt_moe:
                    gush_f.copy_(gush_0)
                    dsh_f.copy_(dsh_0)
                    gue_f.copy_(gue_0)
                    de_f.copy_(de_0)
                    norm_f.copy_(norm_0)
                if s0 >= b:
                    continue

            m_sub = b - s0
            if m_sub <= 0:
                continue
            rel0 = s0 - a
            tgt = ids_1d[s0 + 1 : b + 1]

            zf = z_base_c[rel0:]
            if h_c.is_cuda:
                zf = zf.to(torch.bfloat16).float()
            if dv_c is not None and cand_ids is not None:
                cc = cand_ids[s0:b].long()
                vc = (cc >= 0) & (cc < V)
                cc_pad = torch.where(vc, cc, V)
                veto_val = torch.where(vc, dv_c[rel0:].float(), 0.0)
                z_pad = F.pad(zf, (0, 1), value=0.0).scatter_add_(1, cc_pad, veto_val)
                z_mod = z_pad[:, :V]
                if h_c.is_cuda:
                    z_mod = z_mod.to(torch.bfloat16).float()
            else:
                z_mod = zf

            logp_v = F.log_softmax(z_mod, dim=-1)
            probs_v = logp_v.exp()

            if gl_c is not None and cand_ids is not None:
                gl_sub = gl_c[rel0:].float()
                gl_sub = torch.cat([gl_sub[:, :1], torch.where(vc, gl_sub[:, 1:], -1e9)], dim=-1)
                lpc = F.log_softmax(gl_sub, dim=-1)
                lp_vocab_y = logp_v.gather(1, tgt[:, None])[:, 0]
                lp_mix_y = lm_c[rel0:].gather(1, tgt[:, None])[:, 0]
                r0 = torch.exp((lpc[:, 0] + lp_vocab_y - lp_mix_y).clamp(max=0.0)).clamp(0.0, 1.0)
            else:
                r0 = torch.ones((m_sub,), dtype=torch.float32, device=dev)

            if role_ids is not None:
                r_sub = role_ids[s0:b]
                w_role = torch.where(
                    r_sub >= 5,
                    1.0,
                    torch.where(r_sub == 0, 0.05, w_ctx),
                ).to(torch.float32)
            else:
                w_role = torch.ones((m_sub,), dtype=torch.float32, device=dev)

            w_tok = w_role * (0.20 + 0.80 * r0)
            w_norm = (w_tok / w_tok.sum().clamp(min=4.0)).unsqueeze(1)

            E = probs_v
            E.scatter_add_(1, tgt[:, None], neg_ones[:m_sub])
            E.mul_(w_norm)
            E_dt = E.to(dt)

            if eta_head > 0.0:
                h_sub_f = h_c[rel0:].float()
                G_h = h_sub_f @ h_sub_f.t()
                G_e = (E_dt @ E_dt.t()).float()
                gnorm_h = (G_h * G_e).sum().clamp(min=0.0).sqrt().clamp(min=1e-6)
                scale_h = (-eta_head / gnorm_h).view(1, 1)
                if pull > 0.0:
                    W_head_f.lerp_(W_head_0, pull)
                W_head_f.addmm_((E * scale_h).t(), h_sub_f)

        if adapt_moe:
            with torch.no_grad():
                d_h = (E_dt @ W_head_0_dt).to(dt)
            with torch.enable_grad():
                gush_l = gush_f.to(dt).detach().requires_grad_(True)
                dsh_l = dsh_f.to(dt).detach().requires_grad_(True)
                gue_l = gue_f.to(dt).detach().requires_grad_(True)
                de_l = de_f.to(dt).detach().requires_grad_(True)
                norm_l = norm_f.detach().requires_grad_(True)
                x_rep = moe(
                    x_pre_moe[s0:b].detach(),
                    role_ids[s0:b],
                    copy_feat[s0:b].detach(),
                    moe_views=(gush_l, dsh_l, gue_l, de_l),
                )
                h_rep = (
                    TK.fused_rms_norm(x_rep, norm_l, eps)
                    if use_triton_norm
                    else M.rms_norm(x_rep, norm_l, eps)
                )
                grads = torch.autograd.grad(
                    h_rep, (gush_l, dsh_l, gue_l, de_l, norm_l), grad_outputs=d_h
                )
            with torch.no_grad():
                g_sq = sum(g.float().square().sum() for g in grads)
                gnorm_m = g_sq.clamp(min=0.0).sqrt().clamp(min=1e-6)
                step_m = -eta_moe / gnorm_m
                for w_f, w_0, g_p in zip(
                    (gush_f, dsh_f, gue_f, de_f, norm_f),
                    (gush_0, dsh_0, gue_0, de_0, norm_0),
                    grads,
                ):
                    if pull > 0.0:
                        w_f.lerp_(w_0, pull)
                    w_f.add_(g_p.float() * step_m)

    return lm_out


def calibrate_post_attn_ttt(
    runner,
    holdout_texts,
    seq_len: int,
    device,
    rank: int,
    world: int,
    use_ddp: bool,
    smoke_mode: bool = False,
):
    """Paired holdout selection over `(static, head-only TTT, moe+head TTT)` WITH `SessionPointer` active."""
    from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans, model_output_mask, span_bytes

    saved_rc = runner.bonus
    runner.bonus = None  # Calibrate TTT before RenderCopy so RenderCopy fits on top of chosen TTT

    candidates = [
        {"enabled": False, "chunk": 512, "eta_head": 0.0, "eta_moe": 0.0, "pull": 0.02, "w_ctx": 0.30},
        {"enabled": True, "chunk": 512, "eta_head": 0.06, "eta_moe": 0.0, "pull": 0.02, "w_ctx": 0.30},
        {"enabled": True, "chunk": 512, "eta_head": 0.12, "eta_moe": 0.03, "pull": 0.02, "w_ctx": 0.30},
    ]
    if not smoke_mode:
        candidates.append(
            {"enabled": True, "chunk": 512, "eta_head": 0.20, "eta_moe": 0.05, "pull": 0.025, "w_ctx": 0.30}
        )

    cal_docs = holdout_texts[: (4 if smoke_mode else min(16, len(holdout_texts)))]
    import heapq, time
    t0_cal = time.perf_counter()
    if world <= 1:
        my_docs = list(range(len(cal_docs)))
    else:
        heap = [(0, r) for r in range(world)]
        heapq.heapify(heap)
        buckets = [[] for _ in range(world)]
        for i in sorted(range(len(cal_docs)), key=lambda k: -len(cal_docs[k])):
            w, r = heapq.heappop(heap)
            buckets[r].append(i)
            heapq.heappush(heap, (w + max(1, len(cal_docs[i])), r))
        my_docs = buckets[rank]

    n_cand = len(candidates)
    nll_sums = torch.zeros(n_cand, dtype=torch.float64, device=device)
    byte_sum = torch.zeros(1, dtype=torch.float64, device=device)

    stride = max(1, seq_len // 2)
    with torch.no_grad():
        for d in my_docs:
            if not smoke_mode and (time.perf_counter() - t0_cal) > 40.0:
                break
            txt = cal_docs[d]
            ids = runner.tokenize(txt)
            if len(ids) < 2:
                continue
            spans = tool_args_spans(txt, tool_call_spans(txt, assistant_spans(txt)))
            offs = np.asarray(runner.token_offsets(txt))
            mask = model_output_mask(txt, offs, spans)
            max_hi = min(len(ids), seq_len + stride)
            if max_hi < len(ids):
                char_cap = int(offs[max_hi - 1, 1])
                capped_spans = [(a, min(b, char_cap)) for (a, b) in spans if a < char_cap]
                byte_sum += float(span_bytes(txt, capped_spans))
            else:
                byte_sum += float(span_bytes(txt, spans))
            prev = 0
            for lo in range(0, max_hi, stride):
                hi = min(lo + seq_len, max_hi)
                y = ids[lo:hi]
                idx = np.nonzero(mask[lo + 1 : hi])[0]
                idx = idx[idx + lo + 1 >= prev]
                prev = hi
                if len(idx):
                    y_t = torch.as_tensor(y, dtype=torch.long, device=device)
                    z = torch.as_tensor(idx, dtype=torch.long, device=device)
                    tgt = y_t[z + 1]
                    for c_i, cfg_c in enumerate(candidates):
                        runner.ttt_cfg = cfg_c
                        lg = runner.logits(y_t[None])[0]
                        nll_sums[c_i] += F.cross_entropy(lg.index_select(0, z), tgt, reduction="sum").double()
                        del lg
                if hi == max_hi:
                    break

    if use_ddp and dist.is_initialized():
        dist.all_reduce(nll_sums)
        dist.all_reduce(byte_sum)

    denom = max(1.0, float(byte_sum.item())) * math.log(2.0)
    bpbs = [float(nll_sums[i].item()) / denom for i in range(n_cand)]
    best_i = int(np.argmin(bpbs))
    gain = bpbs[0] - bpbs[best_i]

    # Causality audit on rank 0 before accepting non-zero TTT, then broadcast decision to all ranks
    causal_diff = 0.0
    if best_i > 0 and rank == 0:
        runner.ttt_cfg = candidates[best_i]
        test_len = min(seq_len, 700)
        g_test = torch.Generator(device="cpu").manual_seed(999)
        t_ids = torch.randint(10, min(500, int(runner.model.c["vocab"])), (1, test_len), generator=g_test, dtype=torch.long, device=device)
        t_ids2 = t_ids.clone()
        mut_idx = min(test_len - 2, 512)
        t_ids2[0, mut_idx:] = (t_ids2[0, mut_idx:] + 17) % min(500, int(runner.model.c["vocab"]))
        l1 = runner.logits(t_ids)[0, :mut_idx]
        l2 = runner.logits(t_ids2)[0, :mut_idx]
        causal_diff = float((l1 - l2).abs().max().item()) if mut_idx > 0 else 0.0
        if causal_diff > 5e-4 or gain < (0.0 if smoke_mode else 0.0002):
            best_i = 0
    if use_ddp and dist.is_initialized():
        dec_obj = [best_i, causal_diff]
        dist.broadcast_object_list(dec_obj, src=0)
        best_i, causal_diff = int(dec_obj[0]), float(dec_obj[1])

    chosen = dict(candidates[best_i])
    runner.ttt_cfg = chosen
    runner.bonus = saved_rc
    info = {
        "chosen_idx": best_i,
        "chosen_cfg": chosen,
        "holdout_bpbs": [round(x, 6) for x in bpbs],
        "holdout_gain_bpb": round(bpbs[0] - bpbs[best_i], 6),
        "causal_max_diff": causal_diff,
    }
    if rank == 0:
        print(f"[post_attn_ttt] {info}", flush=True)
    return chosen, info
