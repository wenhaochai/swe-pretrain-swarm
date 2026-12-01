"""Post-training 8-GPU DDP calibration of 3TS Krause-RMS Spherical Dynamic Evaluation + `RenderCopy` (`Bonus`)
on held-out `/data/train` singleton-repo trajectories, with automatic strict causality verification.
"""
import math
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import cuda_kernels as CK
import model as M
import pointer as PTR
import rendercopy as RC
from nanotb.score import (
    assistant_spans,
    model_output_mask,
    span_bytes,
    tool_args_spans,
    tool_call_spans,
)


def verify_stack_causality(
    model: M.MHGAU,
    ctok: M.CopyTikTok,
    seq_len: int,
    dyn_cfg: dict,
    head_fisher,
    pointer,
    device: torch.device,
) -> float:
    """Runs a 2-cut strict causality & multi-doc `<eos>` isolation check on the complete `_M.logits` stack."""
    T_chk = min(int(seq_len), 640)
    if T_chk < 64:
        return 0.0
    wrap = M._M(model, ctok, device, seq_len, dyn_cfg=dyn_cfg, head_fisher=head_fisher, pointer=pointer)
    V = int(model.c["vocab"])
    g = torch.Generator().manual_seed(4242)
    x = torch.randint(0, max(2, min(V - 8, 4096)), (1, T_chk), generator=g, dtype=torch.long)
    eos_id = int(getattr(ctok, "eos_id", model.c.get("eos_id", M.EOS_ID)))
    if hasattr(ctok, "token_to_id"):
        tc = ctok.token_to_id("<tool_call>")
        tr = ctok.token_to_id("<tool_response>")
        etr = ctok.token_to_id("</tool_response>")
        if tr is not None and etr is not None and T_chk >= 200:
            x[0, 20] = int(tr)
            x[0, 90] = int(etr)
        if tc is not None and T_chk >= 200:
            x[0, 110] = int(tc)
            x[0, T_chk // 2 + 40] = int(tc)
    if T_chk >= 240 and 0 <= eos_id < V:
        x[0, T_chk // 2 - 12] = eos_id

    max_diff = 0.0
    for cut in (T_chk // 3 + 7, (2 * T_chk) // 3 + 5):
        if cut >= T_chk - 2:
            continue
        y = x.clone()
        y[:, cut:] = torch.randint(0, max(2, min(V - 8, 4096)), (1, T_chk - cut), generator=g, dtype=torch.long)
        lx = wrap.logits(x)[:, :cut]
        ly = wrap.logits(y)[:, :cut]
        d = float((lx - ly).abs().max().item())
        if d > max_diff:
            max_diff = d
    return max_diff


def calibrate_dynamic_eval(
    model: M.MHGAU,
    ctok: M.CopyTikTok,
    head_fisher: torch.Tensor,
    holdout_texts: list,
    seq_len: int,
    dyn_chunk: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    smoke_mode: bool = False,
    pointer=None,
):
    t0 = time.perf_counter()
    V = int(model.c["vocab"])
    eos_id = int(getattr(ctok, "eos_id", model.c.get("eos_id", M.EOS_ID)))
    role_tbl = M.build_vocab_role_tables(ctok, V, model.c.get("bos_id", M.BOS_ID), eos_id)
    cfg_eot = int(model.c.get("eot_id", -1))
    eot_id = cfg_eot if cfg_eot >= 0 else int(role_tbl.get("eot_id", -1))
    call_tid = ctok.token_to_id("<tool_call>") if hasattr(ctok, "token_to_id") else None
    endcall_tid = ctok.token_to_id("</tool_call>") if hasattr(ctok, "token_to_id") else None
    call_id = -1 if call_tid is None else int(call_tid)
    endcall_id = -1 if endcall_tid is None else int(endcall_tid)
    _, bij_np, _, _ = M.build_transducer_conjugate_tables(ctok, V)
    bij_lut = (
        torch.from_numpy(bij_np).to(device=device, dtype=torch.long)
        if bool((bij_np >= 0).any())
        else None
    )
    hf_dev = head_fisher.to(device=device, dtype=torch.float32) if head_fisher is not None else None
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope = M.rope_tables(seq_len, r_dim, model.c["rope_theta"], device)
    Wh0 = model.lm_head.weight.detach().float()

    chunk_eff = max(128, int(dyn_chunk))
    base_dyn = {
        "enabled": False,
        "head_mode": "sph_multits",
        "chunk": chunk_eff,
        "eta_ultra": 0.0,
        "eta_fast": 0.0,
        "eta_slow": 0.0,
        "dec_ultra": 0.28,
        "dec_fast": 0.065,
        "dec_slow": 0.005,
        "max_rel_tan": 0.25,
        "step_clip_rel": 0.30,
        "gamma_conj": 0.06,
        "gamma_neg": 1.0,
        "r0_pow": 1.0,
        "w_think_ident": 0.12,
        "lr_head": 0.0,
    }
    if smoke_mode:
        cand_cfgs = [
            dict(base_dyn, enabled=False),
            dict(base_dyn, enabled=True, eta_ultra=0.22, eta_fast=0.24, eta_slow=0.10, gamma_conj=0.12),
        ]
    else:
        cand_cfgs = [
            dict(base_dyn, enabled=False),
            dict(base_dyn, enabled=True, eta_ultra=0.12, eta_fast=0.14, eta_slow=0.06, gamma_conj=0.10),
            dict(base_dyn, enabled=True, eta_ultra=0.22, eta_fast=0.24, eta_slow=0.10, gamma_conj=0.14),
            dict(base_dyn, enabled=True, eta_ultra=0.32, eta_fast=0.32, eta_slow=0.13, gamma_conj=0.14),
            dict(base_dyn, enabled=True, eta_ultra=0.30, eta_fast=0.30, eta_slow=0.12, gamma_conj=0.14, gamma_neg=0.75, r0_pow=0.92),
        ]
    n_cands = len(cand_cfgs)

    # Cache trunk outputs per window on local shard so both DynEval selection and RenderCopy fitting run in 1 trunk pass
    cached_windows = []
    part_bytes = np.zeros(2, dtype=np.float64)
    cand_nll = np.zeros((2, n_cands), dtype=np.float64)

    docs_eff = holdout_texts[:4] if smoke_mode else holdout_texts
    with torch.no_grad():
        for d in range(rank, len(docs_eff), max(1, world)):
            txt = docs_eff[d]
            ids = ctok.encode(txt)
            if len(ids) < 2:
                continue
            spans = tool_args_spans(txt, tool_call_spans(txt, assistant_spans(txt)))
            mask = model_output_mask(txt, np.asarray(ctok.token_offsets(txt)), spans)
            part = int(d % 5 == 0)
            part_bytes[part] += float(span_bytes(txt, spans))
            prev = 0
            step_win = max(1, seq_len // 2)
            for lo in range(0, len(ids), step_win):
                hi = min(lo + seq_len, len(ids))
                y = ids[lo:hi]
                idx = np.nonzero(mask[lo + 1 : hi])[0]
                idx = idx[idx + lo + 1 >= prev]
                prev = hi
                if len(idx) > 0 and len(y) >= 2:
                    y_t = torch.as_tensor(y, dtype=torch.long, device=device)
                    cu, _, pos, dk = M.doc_boundaries_and_pos(y_t[None], eos_id=eos_id)
                    cos = rope[0].index_select(0, pos)
                    sin = rope[1].index_select(0, pos)
                    lp = torch.log1p(pos.float() * (1.0 / 16.0))
                    sl = (~dk) | (y_t == eot_id) if eot_id >= 0 else (~dk)
                    if model.use_mos_ptr:
                        h0, h1, log_pi, cand_ids, ptr_logp = model.forward_mos_ptr(
                            y_t, cos, sin, dk, cu, len(y), log_pos=lp, sink_local=sl
                        )
                    else:
                        h0 = model.hidden(y_t, cos, sin, dk, cu, len(y), log_pos=lp, sink_local=sl)
                        h1 = log_pi = cand_ids = ptr_logp = None

                    w_np, reset_np = M.compute_causal_role_and_reset(y, role_tbl, w_think_ident=0.12)
                    w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)

                    ptr_pos = None
                    ptr_state = None
                    if pointer is not None and call_id >= 0:
                        p_pos = PTR.call_positions(y_t, call_id, endcall_id, eot_id, eos=eos_id)
                        if len(p_pos) > 0:
                            ptr_pos = p_pos
                            ptr_state = pointer.prepare(y_t, h0, eos_id=eos_id)

                    idx_t = torch.as_tensor(idx, dtype=torch.long, device=device)
                    tgt_eval = y_t.index_select(0, idx_t + 1)

                    for ci, dcfg in enumerate(cand_cfgs):
                        if model.use_mos_ptr:
                            lg = M.dyn_mos_logits_from_static(
                                Wh0, h0, h1, log_pi, cand_ids, ptr_logp,
                                y_t, w_tgt, w_np, reset_np, hf_dev, dcfg, bij_lut=bij_lut,
                            )
                        else:
                            lg = M.dyn_logits_from_h_static(
                                Wh0, h0, y_t, w_tgt, w_np, reset_np, hf_dev, dcfg, bij_lut=bij_lut,
                            )
                        if ptr_pos is not None:
                            for n0 in range(0, len(ptr_pos), 512):
                                pp = ptr_pos[n0 : n0 + 512]
                                lg[pp] = pointer(y_t, h0, pp, lg[pp], ptr_state)
                        nll_sum = 0.0
                        for i0 in range(0, len(idx_t), 256):
                            zz = idx_t[i0 : i0 + 256]
                            tt = tgt_eval[i0 : i0 + 256]
                            nll_sum += float(F.cross_entropy(lg.index_select(0, zz), tt, reduction="sum").item())
                        cand_nll[part, ci] += nll_sum
                        del lg

                    cached_windows.append((
                        part, y, idx,
                        h0.cpu(),
                        h1.cpu() if h1 is not None else None,
                        log_pi.cpu() if log_pi is not None else None,
                        cand_ids.cpu() if cand_ids is not None else None,
                        ptr_logp.cpu() if ptr_logp is not None else None,
                        w_np, reset_np,
                    ))
                if hi == len(ids):
                    break

    sync_arr = np.concatenate([part_bytes, cand_nll.reshape(-1)]).astype(np.float64)
    sync_t = torch.from_numpy(sync_arr).to(device=device)
    if use_ddp and world > 1:
        dist.all_reduce(sync_t)
    sync_np = sync_t.cpu().numpy()
    tot_bytes = sync_np[:2]
    tot_cand_nll = sync_np[2:].reshape(2, n_cands)

    fit_denom = max(1.0, tot_bytes[0]) * math.log(2.0)
    val_denom = max(1.0, tot_bytes[1]) * math.log(2.0)
    fit_bpb = tot_cand_nll[0] / fit_denom
    val_bpb = tot_cand_nll[1] / val_denom

    best_ci = int(np.argmin(fit_bpb[1:]) + 1) if n_cands > 1 else 0
    dyn_fit_gain = float(fit_bpb[0] - fit_bpb[best_ci])
    dyn_val_gain = float(val_bpb[0] - val_bpb[best_ci])
    chosen_ci = best_ci if (dyn_fit_gain > 1e-4 and dyn_val_gain > 0.0) else 0
    chosen_cfg = dict(cand_cfgs[chosen_ci])

    # Extract RenderCopy candidate features ontop of the chosen (trunk + DynEval + SessionPointer) logits
    samples = [[], []]
    raw_totals = np.zeros((2, 2), dtype=np.float64)
    raw_totals[0, 1] = part_bytes[0]
    raw_totals[1, 1] = part_bytes[1]

    with torch.no_grad():
        for part, y, idx, h0_c, h1_c, lp_c, cid_c, plp_c, w_np, reset_np in cached_windows:
            y_t = torch.as_tensor(y, dtype=torch.long, device=device)
            h0 = h0_c.to(device)
            w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
            if model.use_mos_ptr:
                logits = M.dyn_mos_logits_from_static(
                    Wh0, h0, h1_c.to(device), lp_c.to(device), cid_c.to(device), plp_c.to(device),
                    y_t, w_tgt, w_np, reset_np, hf_dev, chosen_cfg, bij_lut=bij_lut,
                )
            else:
                logits = M.dyn_logits_from_h_static(
                    Wh0, h0, y_t, w_tgt, w_np, reset_np, hf_dev, chosen_cfg, bij_lut=bij_lut,
                )
            if pointer is not None and call_id >= 0:
                p_pos = PTR.call_positions(y_t, call_id, endcall_id, eot_id, eos=eos_id)
                if len(p_pos) > 0:
                    pst = pointer.prepare(y_t, h0, eos_id=eos_id)
                    for n0 in range(0, len(p_pos), 512):
                        pp = p_pos[n0 : n0 + 512]
                        logits[pp] = pointer(y_t, h0, pp, logits[pp], pst)

            for i0 in range(0, len(idx), 256):
                zz = torch.as_tensor(idx[i0 : i0 + 256], dtype=torch.long, device=device)
                raw_totals[part, 0] += float(
                    F.cross_entropy(logits.index_select(0, zz), y_t.index_select(0, zz + 1), reduction="sum").item()
                )

            p, c, f = RC.candidates(y, ctok, eos_id=eos_id)
            sel = np.isin(p, idx)
            p, c, f = p[sel], c[sel], f[sel]
            for i0 in range(0, len(p), 512):
                zz = torch.as_tensor(p[i0 : i0 + 512], dtype=torch.long, device=device)
                ck = torch.as_tensor(c[i0 : i0 + 512], dtype=torch.long, device=device)
                fk = torch.as_tensor(f[i0 : i0 + 512], dtype=torch.float32, device=device)
                lg = logits.index_select(0, zz)
                g_feat, lse, _ = RC.enrich(lg, ck, fk)
                tgt = y_t.index_select(0, zz + 1)[:, None]
                ll = lg.gather(1, tgt) - lse
                hit = (ck == tgt) & (fk[:, :, 0] != 0)
                samples[part].append((g_feat.cpu(), ll.cpu(), hit.cpu()))
            del logits

    cached_windows.clear()

    def _flatten(rows):
        if not rows:
            return None
        return tuple(torch.cat(v, dim=0) for v in zip(*rows))

    local_pack = (_flatten(samples[0]), _flatten(samples[1]), raw_totals)
    if use_ddp and world > 1:
        allparts = [None] * world
        dist.all_gather_object(allparts, local_pack)
    else:
        allparts = [local_pack]

    rc_gain_bpb = 0.0
    fit_pos = 0
    val_pos = 0
    causal_diff = 0.0
    if rank == 0:
        tr_pack = _flatten([s[0] for s in allparts if s[0] is not None])
        va_pack = _flatten([s[1] for s in allparts if s[1] is not None])
        raw_sum = np.sum([s[2] for s in allparts], axis=0)
        if tr_pack is not None and va_pack is not None and len(tr_pack[0]) >= 8 and len(va_pack[0]) >= 4:
            data = tuple(v.to(device) for v in tr_pack)
            valid = tuple(v.to(device) for v in va_pack)
            fit_pos = len(data[0])
            val_pos = len(valid[0])
            net = RC.Bonus().to(device)
            opt_b = torch.optim.AdamW(net.parameters(), lr=0.007)

            def _cost(features, ll, hit):
                b = net(features)
                return torch.log1p(torch.exp(b).sum(1)) - torch.log1p(
                    (torch.exp((b - ll).clamp(max=50.0)) * hit).sum(1)
                )

            n_b_iters = 40 if smoke_mode else 400
            bsz = min(512, len(data[0]))
            with torch.enable_grad():
                for _ in range(n_b_iters):
                    ind = torch.randint(len(data[0]), (bsz,), device=device)
                    loss_b = _cost(*(v.index_select(0, ind) for v in data)).mean()
                    opt_b.zero_grad()
                    loss_b.backward()
                    opt_b.step()

            with torch.no_grad():
                gain_nats = -sum(
                    float(_cost(*(v[i0 : i0 + 1024] for v in valid)).sum().item())
                    for i0 in range(0, len(valid[0]), 1024)
                )
            rc_gain_bpb = gain_nats / (max(1.0, raw_sum[1, 1]) * math.log(2.0))
            if rc_gain_bpb > 0.0:
                chosen_cfg["bonus"] = {k: v.detach().cpu().tolist() for k, v in net.state_dict().items()}

        causal_diff = verify_stack_causality(
            model, ctok, seq_len, chosen_cfg, head_fisher, pointer, device
        )
        if causal_diff > 8e-4:
            print(f"[calibrate] WARNING causal_diff={causal_diff:.6f} > 8e-4; disabling DynEval", flush=True)
            chosen_cfg["enabled"] = False
            chosen_cfg["eta_ultra"] = 0.0
            chosen_cfg["eta_fast"] = 0.0
            chosen_cfg["eta_slow"] = 0.0
            causal_diff = verify_stack_causality(
                model, ctok, seq_len, chosen_cfg, head_fisher, pointer, device
            )

    info = {
        "chosen_dyn_idx": int(chosen_ci),
        "fit_bpb_grid": [round(float(x), 6) for x in fit_bpb.tolist()],
        "val_bpb_grid": [round(float(x), 6) for x in val_bpb.tolist()],
        "dyn_val_gain_bpb": round(float(dyn_val_gain if chosen_ci > 0 else 0.0), 6),
        "rendercopy_val_gain_bpb": round(float(max(0.0, rc_gain_bpb)), 6),
        "rendercopy_enabled": bool("bonus" in chosen_cfg),
        "fit_positions": int(fit_pos),
        "val_positions": int(val_pos),
        "causal_max_diff": round(float(causal_diff), 6),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    if rank == 0:
        print(f"[calibrate] {info}", flush=True)

    if use_ddp and world > 1:
        obj_list = [chosen_cfg if rank == 0 else None, info if rank == 0 else None]
        dist.broadcast_object_list(obj_list, src=0)
        chosen_cfg, info = obj_list[0], obj_list[1]

    return chosen_cfg, info
